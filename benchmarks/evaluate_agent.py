"""Serial GPU ablation. Only --first and --live authorize requests. Default: offline replay."""
import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from benchmarks.agent_metrics import results
from benchmarks.evaluate_backend import rotate
from benchmarks.evaluate_triton import TIMING
from kernelagent.agent.hypotheses import GUIDED, PROMPT
from kernelagent.agent.model_api import model_settings
from kernelagent.benchmarking.experiment import load_object, save_result
from kernelagent.benchmarking.pair import fingerprint
from kernelagent.evidence.verify import open_source_evidence
from kernelagent.runtime.inductor import policy
from kernelagent.workbench.service import Workbench

GOAL = "Reduce end-to-end entry cost vs Eager at the expected call count. Avoid unjustified experiments."
LIMITS = dict(max_candidates=2, compile_budget=2, pair_budget=36)
MODES = ["planner", "feedback", "local"]


def study(contract=15):
    cases = {}
    workloads = [
        ("chain", "x,y", "(x.sigmoid()*x+y)*0.5", 4195328, "triton", 100000),
        # Transformers 4.57.6 activations.py:118, QuickGELUActivation.forward, drop self and annotations.
        ("quick", "input", "input * torch.sigmoid(1.702 * input)", 4194307, "triton", 100000),
        ("reuse", "x", "x.sigmoid()*x + x.sigmoid()", 4194309, "auto", 100000),
        ("branches", "x,y", "x.abs()*x.abs() + y.sigmoid()*y.sigmoid()", 3145733, "auto", 100000),
        ("novel", "x,y", "(x-y*0.25).relu() * (y+0.5).sigmoid() - x", 2097169, "triton", 100000),
        ("shared", "x,y", "(x-y).abs() * (x-y).abs() + x", 2097179, "auto", 100000),
        ("tiny", "x", "x.relu()*x + 0.125", 1027, "triton", 2),
        ("view", "x", "x.view(-1)", 32771, "triton", 100000),
    ]
    timing = TIMING
    if contract == 15:
        timing = dict(TIMING, warmup=128)
        _, params, expr, _, backend, _ = workloads[0]
        workloads.append(("grid", params, expr, 4099, backend, 1000000))
    for label, params, expr, width, backend, calls in workloads:
        scenes = [dict(name=name, seed=seed, args=[dict(shape=[width-offset], dtype="float32", device="cuda")
                                                for _ in params.split(",")])
                  for name, seed, offset in (("visible", 7, 0), ("selection", 11, 127), ("final", 131, 251))]
        cases[label] = dict(source=f"import torch\ndef op({params}):\n    return {expr}\n",
                            settings=dict(timing, scenarios=scenes[:2], final=scenes[-1]),
                            backend=backend, expected_calls=calls)
    order = [[label, i, mode] for j, label in enumerate(cases)
             for i in range(2 if label in ("chain", "reuse", "grid") else 1) for mode in rotate(MODES, i+j)]
    if contract == 15:
        # Preflight is a real multi-route task, counted in its original arm.
        order.insert(0, order.pop(order.index(["reuse", 0, "planner"])))
        return dict(cases=cases, order=order, limits=dict(LIMITS, pair_budget=45, kernel_search="feedback"),
                    goal=GOAL, contract=contract, prompt=fingerprint(GUIDED), metrics="worst-scene-or-one-v2")
    return dict(cases=cases, order=order, limits=LIMITS, goal=GOAL, contract=14, prompt=fingerprint(PROMPT))


def collect(root, task, mode, uid, target, limits):
    work = Workbench(root / "work", wait=True)
    agent = None if mode == "local" else mode
    # A real worker owns each GPU job. Keep its journal until the ZIP is verified.
    with TemporaryDirectory(dir=root) as cache:
        for key in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
            os.environ[key] = str(Path(cache).resolve()/key[:2])
        if not (work.job_dir(uid)/"job.json").exists():
            work.submit_source(uid, "op.py", task["source"], json.dumps(task["settings"]), "op", GOAL,
                               backend=task["backend"], expected_calls=task["expected_calls"], agent=agent, **limits)
        elif work.status(uid)["status"] == "recoverable":
            work.resume(uid)
        if work.status(uid)["status"] != "finished":
            raise RuntimeError(f"inspect worker {uid} under {work.root} before resuming")
        archive = work.run_dir(uid) / "evidence.zip"
        # status() has already verified the completed ZIP. records() checks the frozen assignment.
        archive.rename(target)


def records(root, live=False, first=False, local=False):
    path = root / "suite.json"
    contract = load_object(path)["contract"] if path.exists() else 15
    if contract not in (14, 15) or contract != 15 and (live or local):
        raise ValueError("use a new directory for live studies")
    definition = study(contract)
    limits = definition["limits"]
    if live:
        settings = model_settings("planner")
        model = settings["planner_model"]
        if not model or not settings["base_url"]:
            raise ValueError("missing configured planner or endpoint")
        if not path.exists():
            root.mkdir(parents=True, exist_ok=True)
            if any(root.iterdir()):
                raise ValueError("use an empty study directory")
            save_result(path, dict(definition, model=model, ids=[uuid4().hex for _ in definition["order"]]))
    frozen = load_object(path)
    ids, expected = frozen.pop("ids"), frozen.pop("model")
    max_calls = sum({"local": 0, "planner": 1, "feedback": 2}[m] for _, _, m in definition["order"])
    if (definition != frozen or (live and expected != model) or len(ids) != len(set(ids))
            or len(ids) != len(definition["order"]) or max_calls > 40):
        raise ValueError("study definition, identities or planner differ")
    ready = False
    environments = {}
    for uid, (label, repeat, mode) in zip(ids, frozen["order"], strict=True):
        task = frozen["cases"][label]
        target = root / f"{label}-{repeat}-{mode}.zip"
        missing = not target.exists()
        if missing and local and mode != "local":
            continue
        if missing and (root / "metrics.json").exists():
            raise ValueError("missing evidence in completed study")
        if missing and (live or local):
            if mode != "local" and not first and not ready:
                raise RuntimeError("no validated preflight; use --first for one more task or --local")
            if first and mode == "local":
                continue
            print("collecting", label, repeat, mode, file=sys.stderr, flush=True)
            collect(root, task, mode, uid, target, limits)
        with open_source_evidence(target) as (folder, proof):
            s = load_object(folder / "summary.json")
            plan = load_object(folder / "plan.json")["result"]
            config = policy(task["backend"], task["expected_calls"], limits["compile_budget"],
                            version=frozen["contract"]-5, kernel_search=limits.get("kernel_search", "single"))
            agent = None if mode == "local" else dict(strategy=mode, model=expected)
            decisions = s.get("agent_decisions", [])
            conditions = fingerprint([plan["environment"], plan["input_digests"], plan["runtime"], plan["graph_version"], plan["sm_count"]])
            if (proof["run_id"] != uid or s["contract"] != frozen["contract"] or plan.get("agent") != agent or plan["goal"] != GOAL
                    or plan["compiler"] != config or plan["mode"] != "rules" or plan["search"] != "feedback"
                    or plan["generation"] != "graph-v1" or plan["trace_feedback"]
                    or conditions != environments.setdefault(label, conditions)
                    or s["inputs"] != task["settings"] or (folder/"original.py").read_text("utf8") != task["source"]
                    or any(s["limits"][k] != limits[k] for k in ("pair_budget", "max_candidates"))
                    or any(d["audit"]["source"] != "real_api" for d in decisions)
                    or s["costs"]["models"]["model_calls"] != sum(d["audit"]["attempted"] for d in decisions)):
                raise ValueError(f"experiment conditions differ for {target.name}")
            yield label, repeat, mode, s
            ready |= bool(decisions and decisions[0]["audit"]["status"] == "validated")
        if first and missing:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--first", action="store_true", help="one missing live task only")
    group.add_argument("--local", action="store_true", help="complete deterministic controls only")
    group.add_argument("--replay", action="store_true", help="offline verification (default)")
    group.add_argument("--live", action="store_true", help="collect missing tasks with real API")
    args = parser.parse_args()
    rows = list(records(args.root, args.first or args.live, args.first, args.local))
    report = dict(planned=len(load_object(args.root/"suite.json")["order"]), verified=len(rows), groups=results(rows))
    path = args.root / "metrics.json"
    if path.exists() and fingerprint(load_object(path)) != fingerprint(report):
        raise ValueError("study metrics differ from verified experiments")
    if args.live and len(rows) == report["planned"] and not path.exists():
        save_result(path, report)
    print(json.dumps(report, indent=2))
