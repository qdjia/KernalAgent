"""Frozen whole-entry direct JIT study, one attempt per case. No model or hand-written kernel."""
import argparse
import ast
import json
from multiprocessing import get_context
from statistics import mean
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4

from kernelagent.benchmarking.experiment import load_object, save_result
from kernelagent.benchmarking.pair import execution_lock, fingerprint
from kernelagent.evidence.verify import open_source_evidence
from kernelagent.runtime import inductor as engine
from kernelagent.runtime.inputs import inputs_for, load_entry, validation_case
from kernelagent.runtime.trials import measure_pairs, paired_statistics, pair_schedule, verify_pair_samples
from kernelagent.workbench.service import Workbench
from kernelagent.workbench.worker import run


# Group membership and expected support are fixed before measurement.
PUBLIC = {
    "gate": "def gate(x,y):\n    t=x.sigmoid()*x\n    return (t+y)*0.5",
    "silu": "def smooth(p): return torch.nn.functional.silu(p) + p",
    "affine": "def combine(a,b,c): return a*b+c",
    "half": "def mirror(x): return x.half().float().abs() + x",
}
HELD = {
    "ramp": "def ramp(z): return ((z - 0.25).relu()*1.5 + z).sigmoid()",
    "fanout": "def fork(u,w):\n    r=(u-w).abs()\n    return r*r + r",
    "scale": "def scale(y): return (-y.abs()).exp() / 2.0",
    "join": "def join(p,q): return torch.add(torch.mul(torch.sigmoid(p),p),q)*0.5",
    "ratio": "def ratio(x,y): return x / (1.0 + y.abs()) - x",
}
NEGATIVE = {
    "reduce": "def project(a): return (a*a).sum(-1)",
    "broadcast": "def offset(x,b): return (x+b).relu()",
    "strided": "def invert(x): return (-x).relu()",
    "alias": "def expose(x): return x, x.exp().relu()",
}
BUDGET = dict(max_candidates=1, compile_budget=1, expected_calls=100000, pair_budget=18)
TIMING = dict(warmup=24, samples=21, block_size=16, rounds=3, rtol=.001, atol=.0001)


def suite():
    for label, body in {**PUBLIC, **HELD, **NEGATIVE}.items():
        fn = ast.parse(body).body[0]
        cases = []
        for name, seed, n in (("visible", 7, 1024), ("selection", 11, 967), ("final", 131, 723)):
            args = []
            for i in range(len(fn.args.args)):
                shape = [n, 4097]
                if label == "scale":
                    shape = [n + 1]
                if label == "fanout":
                    shape = [n, 16, 257]
                if label == "broadcast" and i:
                    shape = [4097]
                args.append(dict(shape=shape, device="cuda", dtype="float16" if label in {"ramp", "join"} else "float32",
                                 layout="strided" if label == "strided" else "contiguous"))
            cases.append(dict(name=name, seed=seed, args=args))
        yield label, dict(source="import torch\n" + body + "\n", entry=fn.name, expected=label not in NEGATIVE,
                          held=label in HELD, settings=dict(TIMING, scenarios=cases[:2], final=cases[2]))


def contrast(folder, summary):
    """Direct paired control on public Visible, independent of winner selection."""
    import torch

    settings = summary["inputs"]
    plan = load_object(folder / "plan.json")["result"]
    case = settings["scenarios"][0]
    args, digests = inputs_for(case)
    if digests != plan["input_digests"]["visible"]:
        raise ValueError("contrast input mismatch")
    trial = summary["attempts"][0]
    base, direct = [load_entry(p.read_text("utf8"), p, summary["entry"], kernel=k) for p, k in (
        (folder / "original.py", None), (folder / trial["folder"] / "candidate.py", engine.symbol(trial["candidate_id"])))]
    result = dict(run_id=summary["run_id"], checks={}, pairs={})
    functions = {"eager": base}
    with execution_lock(Path.home()/".kernelagent/gpu-benchmark.lock"), torch.no_grad(), TemporaryDirectory() as temp:
        for name, fn in (("inductor", base), ("triton", direct)):
            key = engine.symbol(trial["candidate_id"]) if name == "triton" else None
            config = dict(settings, case=validation_case(plan, case), kernel=key)
            check, obj = engine.prepare(base, fn, args, config, fingerprint([summary["run_id"], name]))
            result["checks"][name] = check
            if check["passed"]:
                functions[name] = obj
        for left, right in (("eager", "inductor"), ("eager", "triton"), ("inductor", "triton")):
            if left not in functions or right not in functions:
                continue
            label = left + "-" + right
            lhs = base if left == "eager" else functions[left].fn
            row = measure_pairs(Path(temp)/label, "visible", dict(baseline=lhs, candidate=functions[right].fn),
                                args, settings, fingerprint([digests, label]), lambda *_: None,
                                quality=True, compiled=functions[right])
            result["pairs"][label] = [{k:v for k,v in p.items() if k != "evidence"} for p in row["pairs"]]
    return result


def run_case(root, label, task):
    import torch

    with TemporaryDirectory(dir=root) as tmp:
        work = Workbench(Path(tmp))
        uid = uuid4().hex
        with patch("kernelagent.workbench.service.subprocess.Popen"):
            job = work.submit_source(uid, "op.py", task["source"], json.dumps(task["settings"]), task["entry"],
                                     "Fuse a pointwise chain", backend="triton", **BUDGET)
        run(Path(tmp), uid, job["attempt"], archive=True)
        state = work.read_job(uid)
        if state["worker"] != "finished":
            raise RuntimeError(f"{label}: {state['error']}")
        (work.run_dir(uid) / "evidence.zip").rename(root / f"{label}.zip")
    return torch.cuda.max_memory_allocated()


def collect(root, tasks):
    import torch

    root.mkdir(parents=True, exist_ok=False)
    save_result(root / "suite.json", tasks)
    start = perf_counter()
    # Long-lived Windows Kineto sessions can omit the first launch. Isolate
    # each case exactly as the Workbench does, without repeating missing traces.
    peaks = []
    with get_context("spawn").Pool(1, maxtasksperchild=1) as pool:
        for label, task in tasks["cases"].items():
            peaks.append(pool.apply(run_case, (root, label, task)))
            print(label, round(perf_counter() - start, 2), flush=True)
    elapsed = perf_counter()-start
    with open_source_evidence(root / "gate.zip") as (folder, _):
        summary = load_object(folder / "summary.json")
        direct = contrast(folder, summary) if summary["attempts"] else None
    save_result(root / "control.json", dict(elapsed_s=elapsed, total_s=perf_counter()-start,
                                            peak_bytes=max(*peaks, torch.cuda.max_memory_allocated()), direct=direct))


def replay(root, tasks):
    if tasks != load_object(root / "suite.json"):
        raise ValueError("suite definition changed")
    control = load_object(root / "control.json")
    direct = control["direct"]
    timings, pairs, stable, wins, expected, rejected = [], 0, 0, 0, 0, 0
    for label, task in tasks["cases"].items():
        with open_source_evidence(root / f"{label}.zip") as (folder, proof):
            s = load_object(folder / "summary.json")
            if ((folder/"original.py").read_text("utf8") != task["source"] or s["inputs"] != task["settings"]
                    or s["entry"] != task["entry"] or s["compiler"]["policy"] != engine.policy("triton", BUDGET["expected_calls"], BUDGET["compile_budget"], version=5)
                    or any(s["limits"][key] != BUDGET[key] for key in ("max_candidates", "pair_budget")) or s["costs"]["models"]["model_calls"]):
                raise ValueError(f"workload mismatch: {label}")
            trial = next(iter(s["attempts"]), None)
            if label == "gate" and direct:
                if proof["run_id"] != direct["run_id"] or not trial:
                    raise ValueError("wrong control workload")
                for name, check in direct["checks"].items():
                    key = engine.symbol(trial["candidate_id"]) if name == "triton" else None
                    engine.validate_preparation(check, fingerprint([proof["run_id"], name]),
                                                case=s["inputs"]["scenarios"][0], kernel=key)
            expected += task["expected"]
            rejected += not task["expected"] and not trial
            wins += s["recommended"]
            pairs += s["completed_pairs"]
            if trial:
                info = trial["correctness"]["visible"]["execution"]
                timings.append((s["selection"]["compiler"]["generation_ms"], info.get("jit_ms")))
                stable += bool(trial["measurements"]) and all(
                    row["quality"]["status"] == "stable" for row in trial["measurements"].values())
            outcome = trial["outcome"] if trial else s["selection"]["reason"]
            print(label, task["expected"], outcome, s["recommended"], s["completed_pairs"])
    print("supported", expected, "attempted", len(timings), "stable", stable, "recommended", wins,
          "negatives rejected", rejected, "pairs", pairs, "elapsed_s", control["total_s"])
    if timings:
        print("mean generation_ms", mean(t for t, _ in timings))
        if jit := [t for _, t in timings if t is not None]:
            print("completed JIT", len(jit), "mean jit_ms", mean(jit))
    if direct:
        for name, pairs in direct["pairs"].items():
            left, right = name.split("-")
            if any(not direct["checks"][arm]["passed"] for arm in (left, right) if arm != "eager"):
                raise ValueError("direct comparison without successful preparation")
            check = direct["checks"][right]["execution"]
            for p, scheduled in zip(pairs, pair_schedule("visible", TIMING["rounds"]), strict=True):
                if (p["id"], p["phase"], p["order"]) != scheduled:
                    raise ValueError("direct control schedule mismatch")
                verify_pair_samples(p, TIMING["samples"], name)
                if count := p["order"].count("candidate"):
                    info = p["execution"]
                    if (info["graphs"] != 1 or info["dispatches"] != count * engine.calls_per_arm(TIMING)
                            or right == "triton" and info["binaries"] != [check["binary"]]):
                        raise ValueError("direct dispatch differs")
            row = paired_statistics(pairs, quality=True)
            print(name, row["baseline_ms"], row["candidate_ms"], row["speedup"], row["verdict"], row["quality"]["status"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    tasks = dict(cases=dict(suite()), budget=BUDGET, control="gate visible, all three direct paired contrasts")
    if not args.replay:
        collect(args.root, tasks)
    replay(args.root, tasks)
