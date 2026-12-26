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
from kernelagent.runtime.inputs import inputs_for, load_entry, measure_entry, validation_case
from kernelagent.runtime.trials import (arm_record, measure_pairs, paired_statistics, pair_schedule, sysinfo,
                                        verify_check, verify_pair_record, verify_pair_samples)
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
WARM_TIMING = dict(TIMING, warmup=128)
ROW_TIMING = dict(WARM_TIMING, block_size=64)
CONTRACT = engine.POLICY_VERSION + 5


AUDIT = {
    "gate": PUBLIC["gate"],
    "amber": "def amber(a,b):\n    t=(a-b).abs()\n    return (t*t+a).sigmoid()*0.625",
    "zip": "def zip(u,v):\n    t=(u+v*0.25).relu()\n    return (t*v-t)*0.5",
}


def suite(audit=False):
    cases_by_name = AUDIT if audit else {**PUBLIC, **HELD, **NEGATIVE}
    for label, body in cases_by_name.items():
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
                args.append(dict(shape=shape, device="cuda", dtype="float16" if label in {"ramp", "join", "zip"} else "float32",
                                 layout="strided" if label == "strided" else "contiguous"))
            cases.append(dict(name=name, seed=seed, args=args))
        yield label, dict(source="import torch\n" + body + "\n", entry=fn.name, expected=label not in NEGATIVE,
                          held=label in HELD or audit and label != "gate", settings=dict(TIMING, scenarios=cases[:2], final=cases[2]))


CONTRASTS = (("eager", "inductor"), ("eager", "triton"), ("inductor", "triton"))


def control_spec(plan, summary):
    case = summary["inputs"]["scenarios"][0]
    trial = next(iter(summary["attempts"]), None)
    kernel = engine.symbol(trial["candidate_id"]) if trial else None
    row = kernel and engine.row_anchor(kernel) is not None
    timing = {k: summary["inputs"][k] for k in TIMING} if row else TIMING
    if row:
        study = [timing, CONTRASTS, summary["limits"], plan["source_sha256"]]
        item = next(i for i in summary["selection"]["eligible"] if i["id"] == trial["candidate_id"])
        config = item["program"]["config"]
    else:
        study = [TIMING, BUDGET, CONTRASTS, PUBLIC["gate"]]
        config = plan["compiler"]["config"]
    return dict(version=3 if row else 2, study=fingerprint(study),
                run_id=plan["run_id"], plan=fingerprint(plan), original=plan["source_sha256"],
                scenario=case, inputs=plan["input_digests"]["visible"], timing=timing,
                inductor=engine.CONFIG, triton=config,
                candidate=trial["candidate_sha256"] if trial else None,
                symbol=kernel)


def binding_for(spec, checks, left, right):
    return dict(candidate_id=f"{left}-{right}", context=fingerprint([spec, left, right, checks]))


def backend_exclusions(plan, summary, spec):
    env = plan["environment"]
    if not env:
        return dict.fromkeys(("inductor", "triton"), plan["probe"]["kind"])
    return {"inductor": engine.unavailable(env),
            "triton": engine.direct_unavailable(env) or (None if spec["symbol"] else summary["selection"]["reason"])}


def prepare_controls(folder, summary, plan, spec):
    case = spec["scenario"]
    args, digests = inputs_for(case)
    if digests != spec["inputs"]:
        raise ValueError("contrast input mismatch")
    original = folder / "original.py"
    base = load_entry(original.read_text("utf8"), original, plan["entry"])
    checks = {}
    functions = {"eager": base}
    objects = {}
    if sysinfo() != plan["runtime"] or plan["environment"] and engine.environment() != plan["environment"]:
        raise ValueError("direct control environment differs from the frozen workload")
    for name, reason in backend_exclusions(plan, summary, spec).items():
        if reason:
            checks[name] = dict(unavailable=reason)
            continue
        kernel = spec["symbol"] if name == "triton" else None
        config = dict(spec["timing"], case=validation_case(plan, case), kernel=kernel)
        identity = fingerprint([spec, name])
        if kernel:
            path = folder / summary["attempts"][0]["folder"] / "candidate.py"
            fn = load_entry(path.read_text("utf8"), path, plan["entry"], kernel=kernel)
            check, obj = engine.prepare(base, fn, args, config, identity)
        else:
            from torch._inductor.utils import run_and_get_code
            (check, obj), sources = run_and_get_code(engine.prepare, base, base, args, config, identity)
            if check["passed"]:
                if not sources:
                    raise ValueError("missing generated Inductor code")
                check["execution"]["code_sha256"] = fingerprint(sources)
        checks[name] = check
        if check["passed"]:
            functions[name] = obj.fn
            objects[name] = obj
    return args, functions, objects, checks


def contrast(folder, summary):
    """Direct paired control on public Visible, independent of winner selection."""
    import torch

    plan = load_object(folder / "plan.json")["result"]
    spec = control_spec(plan, summary)
    pairs = {}
    with execution_lock(Path.home()/".kernelagent/gpu-benchmark.lock"), torch.no_grad(), TemporaryDirectory() as temp:
        args, functions, objects, checks = prepare_controls(folder, summary, plan, spec)
        for left, right in CONTRASTS:
            if left not in functions or right not in functions:
                continue
            binding = binding_for(spec, checks, left, right)
            label = binding["candidate_id"]
            arms = []

            def timed(fn, inputs, settings):
                name = left if fn is functions[left] else right
                obj = objects.get(name)
                if obj:
                    before = obj.calls
                    samples = measure_entry(fn, inputs, settings)
                    artifact = obj.last_binary if name == "triton" else checks[name]["execution"]["code_sha256"]
                    count, graphs = obj.calls - before, obj.graphs
                else:
                    count = graphs = 0

                    def eager(*values):
                        nonlocal count
                        count += 1
                        return fn(*values)

                    samples = measure_entry(eager, inputs, settings)
                    artifact = spec["original"]
                arms.append(arm_record(binding, len(arms), name, artifact, graphs, count, samples))
                return samples

            row = measure_pairs(Path(temp)/label, "visible", dict(baseline=functions[left], candidate=functions[right]),
                                args, spec["timing"], fingerprint(binding), lambda *_: None, quality=True,
                                measure=timed, binding=binding)
            pairs[label] = row["pairs"]
            for i, pair in enumerate(pairs[label]):
                del pair["evidence"]
                pair["arms"] = arms[2*i:2*i+2]
    return dict(spec=spec, checks=checks, pairs=pairs)


def verified_backends(spec, checks, plan, summary):
    timing = spec["timing"]
    artifacts = {"eager": spec["original"]}
    case = validation_case(plan, spec["scenario"])
    for name, reason in backend_exclusions(plan, summary, spec).items():
        check = checks[name]
        kernel = spec["symbol"] if name == "triton" else None
        if reason:
            if check != dict(unavailable=reason):
                raise ValueError("inconsistent backend availability")
            continue
        if "execution" not in check:
            raise ValueError("missing direct preparation")
        engine.validate_preparation(check, fingerprint([spec, name]), case=case, kernel=kernel)
        verify_check(case, check, timing)
        if check["passed"]:
            artifact = check["execution"]["binary" if kernel else "code_sha256"]
            if len(bytes.fromhex(artifact)) != 32:
                raise ValueError("invalid compiled artifact")
            if kernel:
                visible = summary["attempts"][0]["correctness"]["visible"]
                if visible["passed"] and visible["execution"]["binary"] != artifact:
                    raise ValueError("control binary differs from the visible candidate")
            artifacts[name] = artifact
    return artifacts


def verify_direct(direct, plan, summary):
    spec = control_spec(plan, summary)
    if (not direct or direct.get("spec") != spec or set(direct) != {"spec", "checks", "pairs"}
            or set(direct["checks"]) != {"inductor", "triton"}):
        raise ValueError("missing or mismatched three-backend control")
    timing = spec["timing"]
    checks = direct["checks"]
    artifacts = verified_backends(spec, checks, plan, summary)
    expected = {a+"-"+b: (a,b) for a,b in CONTRASTS if a in artifacts and b in artifacts}
    if set(direct["pairs"]) != expected.keys():
        raise ValueError("incomplete or unexpected direct controls")
    results = {}
    for label, (left, right) in expected.items():
        binding = binding_for(spec, checks, left, right)
        pairs = direct["pairs"][label]
        schedule = pair_schedule("visible", timing["rounds"])
        for i, (pair, (key, phase, order)) in enumerate(zip(pairs, schedule, strict=True)):
            if pair.get("binding") != binding:
                raise ValueError(f"wrong direct control identity: {label}/{key}")
            verify_pair_record(pair, f"{label}/{key}", phase, order, binding, timing["samples"])
            arms = []
            for j, role in enumerate(order):
                name = left if role == "baseline" else right
                arms.append(arm_record(binding, i*2+j, name, artifacts[name], int(name != "eager"),
                                       engine.calls_per_arm(timing), pair["samples_ms"][j]))
            if fingerprint(pair.get("arms")) != fingerprint(arms):
                raise ValueError(f"dispatch or samples differ: {label}/{key}")
        results[label] = paired_statistics(pairs, quality=True)
    return results


def run_case(root, label, task, budget=BUDGET):
    import torch

    with TemporaryDirectory(dir=root) as tmp:
        work = Workbench(Path(tmp))
        uid = uuid4().hex
        with patch("kernelagent.workbench.service.subprocess.Popen"):
            job = work.submit_source(uid, "op.py", task["source"], json.dumps(task["settings"]), task["entry"],
                                     "Fuse a pointwise chain", backend="triton", **budget)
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
        direct = contrast(folder, summary)
    save_result(root / "control.json", dict(elapsed_s=elapsed, total_s=perf_counter()-start,
                                            peak_bytes=max(*peaks, torch.cuda.max_memory_allocated()), direct=direct))


def replay(root, tasks):
    frozen = load_object(root / "suite.json")
    legacy = "control_version" not in frozen
    if legacy:
        tasks = {k:v for k,v in tasks.items() if k not in ("control_version", "contract")}
    elif "contract" not in frozen:
        tasks = {k:v for k,v in tasks.items() if k != "contract"}
    elif frozen["contract"] in (14, 15, 16, 17):
        tasks = dict(tasks, contract=frozen["contract"])
    if tasks != frozen:
        raise ValueError("suite definition changed")
    control = load_object(root / "control.json")
    direct = control.get("direct")
    policy = engine.policy("triton", BUDGET["expected_calls"], BUDGET["compile_budget"],
                           version=frozen["contract"]-5 if "contract" in frozen else 5 if legacy else 6,
                           kernel_search="single" if "contract" in frozen else None)
    timings, pairs, stable, wins, expected, rejected = [], 0, 0, 0, 0, 0
    for label, task in tasks["cases"].items():
        with open_source_evidence(root / f"{label}.zip") as (folder, proof):
            s = load_object(folder / "summary.json")
            if ((folder/"original.py").read_text("utf8") != task["source"] or s["inputs"] != task["settings"]
                    or s["entry"] != task["entry"] or s["compiler"]["policy"] != policy
                    or any(s["limits"][key] != BUDGET[key] for key in ("max_candidates", "pair_budget")) or s["costs"]["models"]["model_calls"]):
                raise ValueError(f"workload mismatch: {label}")
            trial = next(iter(s["attempts"]), None)
            if label == "gate" and not legacy:
                results = verify_direct(direct, load_object(folder / "plan.json")["result"], s)
                for name, check in direct["checks"].items():
                    if not check.get("passed"):
                        print(name, "unavailable or unconfirmed", check.get("unavailable") or check["kind"])
            if label == "gate" and legacy and direct:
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
                for scene, row in trial["measurements"].items():
                    if row["quality"]["status"] == "unstable":
                        print(label, scene, "A/A threshold (us)", round(row["threshold_ms"] * 1000, 3))
                        for issue in row["quality"]["issues"]:
                            if issue["kind"] != "spike":
                                print(" ", issue["kind"], issue["source"][0], round(issue["ratio"], 3))
            outcome = trial["outcome"] if trial else s["selection"]["reason"]
            print(label, task["expected"], outcome, s["recommended"], s["completed_pairs"])
    print("supported", expected, "attempted", len(timings), "stable", stable, "recommended", wins,
          "negatives rejected", rejected, "pairs", pairs, "elapsed_s", control["total_s"])
    if timings:
        print("mean generation_ms", mean(t for t, _ in timings))
        if jit := [t for _, t in timings if t is not None]:
            print("completed JIT", len(jit), "mean jit_ms", mean(jit))
    if not legacy:
        for name, row in results.items():
            print(name, row["baseline_ms"], row["candidate_ms"], row["speedup"], row["verdict"], row["quality"]["status"])
        return
    print("Legacy control: descriptive samples only. Arm identity and completeness unverified.")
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
            print(name, "legacy ratio", row["speedup"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--audit", action="store_true", help="gate and two unseen pointwise entries")
    args = parser.parse_args()
    tasks = dict(cases=dict(suite(args.audit)), contract=CONTRACT, control_version=2, budget=BUDGET, control="gate visible, all three direct paired contrasts")
    if not args.replay:
        collect(args.root, tasks)
    replay(args.root, tasks)
