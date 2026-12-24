"""Serial GPU ablation. Only --first and --live authorize requests. Default: offline replay."""
import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from statistics import geometric_mean, mean
from tempfile import TemporaryDirectory
from uuid import uuid4

from benchmarks.evaluate_backend import rotate
from benchmarks.evaluate_triton import TIMING
from kernelagent.agent.hypotheses import PROMPT
from kernelagent.agent.model_api import model_settings
from kernelagent.benchmarking.experiment import load_object, save_result
from kernelagent.benchmarking.pair import fingerprint
from kernelagent.evidence.verify import open_source_evidence
from kernelagent.runtime.inductor import policy
from kernelagent.workbench.service import Workbench

GOAL = "Reduce end-to-end entry cost vs Eager at the expected call count. Avoid unjustified experiments."
LIMITS = dict(max_candidates=2, compile_budget=2, pair_budget=36)
MODES = ["planner", "feedback", "local"]


def study():
    cases = {}
    for label, params, expr, width, backend, calls in (
        ("chain", "x,y", "(x.sigmoid()*x+y)*0.5", 4195328, "triton", 100000),
        # Transformers 4.57.6 activations.py:118, QuickGELUActivation.forward, drop self and annotations.
        ("quick", "input", "input * torch.sigmoid(1.702 * input)", 4194307, "triton", 100000),
        ("reuse", "x", "x.sigmoid()*x + x.sigmoid()", 4194309, "auto", 100000),
        ("branches", "x,y", "x.abs()*x.abs() + y.sigmoid()*y.sigmoid()", 3145733, "auto", 100000),
        ("novel", "x,y", "(x-y*0.25).relu() * (y+0.5).sigmoid() - x", 2097169, "triton", 100000),
        ("shared", "x,y", "(x-y).abs() * (x-y).abs() + x", 2097179, "auto", 100000),
        ("tiny", "x", "x.relu()*x + 0.125", 1027, "triton", 2),
        ("view", "x", "x.view(-1)", 32771, "triton", 100000),
    ):
        scenes = [dict(name=name, seed=seed, args=[dict(shape=[width-offset], dtype="float32", device="cuda")
                                                for _ in params.split(",")])
                  for name, seed, offset in (("visible", 7, 0), ("selection", 11, 127), ("final", 131, 251))]
        cases[label] = dict(source=f"import torch\ndef op({params}):\n    return {expr}\n",
                            settings=dict(TIMING, scenarios=scenes[:2], final=scenes[-1]),
                            backend=backend, expected_calls=calls)
    order = [[label, i, mode] for j, label in enumerate(cases)
             for i in range(2 if label in ("chain", "reuse") else 1) for mode in rotate(MODES, i+j)]
    return dict(cases=cases, order=order, limits=LIMITS, goal=GOAL, contract=14, prompt=fingerprint(PROMPT))


def collect(root, task, mode, uid, target):
    work = Workbench(root / "work", wait=True)
    agent = None if mode == "local" else mode
    # A real worker owns each GPU job. Keep its journal until the ZIP is verified.
    with TemporaryDirectory(dir=root) as cache:
        for key in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
            os.environ[key] = str(Path(cache).resolve()/key[:2])
        if not (work.job_dir(uid)/"job.json").exists():
            work.submit_source(uid, "op.py", task["source"], json.dumps(task["settings"]), "op", GOAL,
                               backend=task["backend"], expected_calls=task["expected_calls"], agent=agent, **LIMITS)
        elif work.status(uid)["status"] == "recoverable":
            work.resume(uid)
        if work.status(uid)["status"] != "finished":
            raise RuntimeError(f"inspect worker {uid} under {work.root} before resuming")
        archive = work.run_dir(uid) / "evidence.zip"
        # status() has already verified the completed ZIP. records() checks the frozen assignment.
        archive.rename(target)


def records(root, live=False, first=False, local=False):
    definition = study()
    path = root / "suite.json"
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
        if missing and (live or local):
            if mode != "local" and not first and not ready:
                raise RuntimeError("no validated preflight; use --first for one more task or --local")
            if first and mode == "local":
                continue
            print("collecting", label, repeat, mode, file=sys.stderr, flush=True)
            collect(root, task, mode, uid, target)
        with open_source_evidence(target) as (folder, proof):
            s = load_object(folder / "summary.json")
            plan = load_object(folder / "plan.json")["result"]
            config = policy(task["backend"], task["expected_calls"], LIMITS["compile_budget"],
                            version=frozen["contract"]-5, kernel_search="single")
            agent = None if mode == "local" else dict(strategy=mode, model=expected)
            decisions = s.get("agent_decisions", [])
            conditions = fingerprint([plan["environment"], plan["input_digests"], plan["runtime"], plan["graph_version"]])
            if (proof["run_id"] != uid or s["contract"] != frozen["contract"] or plan.get("agent") != agent or plan["goal"] != GOAL
                    or plan["compiler"] != config or plan["mode"] != "rules" or plan["search"] != "feedback"
                    or plan["generation"] != "graph-v1" or plan["trace_feedback"]
                    or conditions != environments.setdefault(label, conditions)
                    or s["inputs"] != task["settings"] or (folder/"original.py").read_text("utf8") != task["source"]
                    or any(s["limits"][k] != LIMITS[k] for k in ("pair_budget", "max_candidates"))
                    or any(d["audit"]["source"] != "real_api" for d in decisions)
                    or s["costs"]["models"]["model_calls"] != sum(d["audit"]["attempted"] for d in decisions)):
                raise ValueError(f"experiment conditions differ for {target.name}")
            yield label, repeat, mode, s
            ready |= bool(decisions and decisions[0]["audit"]["status"] == "validated")
        if first and missing:
            break


def results(rows):
    """Keep failed API tasks in their assigned arms. Match controls by workload and repeat."""
    report = {}
    controls = {(label, i): s for label, i, mode, s in rows if mode == "local"}
    for group in MODES:
        tasks = [(name, i, s) for name, i, mode, s in rows if mode == group]
        if not tasks:
            continue
        totals, failures, outcomes = Counter(), Counter(), Counter()
        search_ms, cases, ratios = [], {}, []
        models = set()
        for label, i, s in tasks:
            decisions = s.get("agent_decisions", [])
            costs = s["costs"]
            compiler = s["compiler"]
            calls = costs["models"]
            totals.update(tasks=1, recommended=int(s["recommended"]), pairs=costs["gpu_pairs"],
                          worker_ms=s["elapsed_current_process_ms"], prepares=compiler["prepares"],
                          confirmed=compiler["confirmed"], tasks_with_decisions=int(bool(decisions)),
                          pair_wall_ms=costs["gpu_wall_ms"], prepare_ms=compiler["prepare_ms"],
                          reused=len(s.get("reused_turns", [])), attempted=calls["model_calls"],
                          changed=calls["action_changes"], model_ms=calls["model_ms"],
                          unknown_duration=calls["model_durations_unknown"])
            for d in decisions:
                audit = d["audit"]
                models.add(audit["model"])
                adopted = audit["status"] == "validated"
                totals.update(returned=int(audit["returned"]), validated=int(adopted), adopted=int(adopted),
                              invalid=int(audit["returned"] and not adopted),
                              bad_refs=int(audit.get("detail") == "unsupported facts"),
                              illegal_action=int(audit.get("detail") == "illegal action"),
                              feedback_trials=int(adopted and audit["turn"] == 2 and d["selected"] != "stop"),
                              stops=int(adopted and d["selected"] == "stop"))
                if not adopted:
                    failures[audit["reason"]] += 1
                if audit["attempted"]:
                    for key in ("prompt_tokens", "completion_tokens"):
                        if key not in audit["usage"]:
                            totals["unknown_"+key] += 1
                        else:
                            totals[key] += audit["usage"][key]
            if s["search_wall_ms"] is not None:
                search_ms.append(s["search_wall_ms"])
            trials = []
            for trial, fact in zip(s["attempts"], s["feedback"], strict=True):
                checks = trial["correctness"].values()
                measurements = trial["measurements"]
                execution = fact["check"].get("execution", {})
                outcomes[trial["outcome"]] += 1
                totals.update(trials=1, correct=int(all(c["passed"] for c in checks)),
                              measured=int(bool(measurements)),
                              stable=int(bool(measurements) and all(r["quality"]["status"] == "stable"
                                                                   for r in measurements.values())))
                if "economics" in trial:
                    totals.update(compile_trials=1, dispatched=int(fact["check"]["passed"]))
                trials.append(dict(id=trial["candidate_id"], outcome=trial["outcome"], kernels=execution.get("kernels"),
                                   ratios={k: v["speedup"] for k, v in measurements.items()}))
            control = controls.get((label, i))
            matched = control and control["runtime"] == s["runtime"] and (
                sorted(r["id"] for r in s["selection"]["eligible"]) ==
                sorted(r["id"] for r in control["selection"]["eligible"]))
            fresh = s.get("deployment", {}).get("fresh_process", {})
            # An unconfirmed patch never contributes its point estimate to deployed speed.
            ratios.append(min(r["speedup"] for r in s["measurements"].values()) if s["recommended"] else 1)
            cases[f"{label}-{i}"] = dict(actions=[d["selected"] for d in decisions], deployed_ratio=ratios[-1],
                                          adopted=[d["audit"]["status"] == "validated" for d in decisions],
                                          pairs=costs["gpu_pairs"], search_ms=s["search_wall_ms"],
                                          calls=calls["model_calls"], model_ms=calls["model_ms"], tokens=calls["tokens"] or None,
                                          same_space=matched, original_kernels=s["selection"]["compiler"]["visible_kernels"],
                                          trials=trials, selected=s["selected"], stop=s["stop"],
                                          deployment_extra_ms=fresh.get("estimate", {}).get("extra_ms"))
        report[group] = dict(counts=totals, planner_models=sorted(models), fallbacks=failures, outcomes=outcomes,
                             mean_search_ms=mean(search_ms) if search_ms else None,
                             timed=len(search_ms), geometric_speedup=geometric_mean(ratios), cases=cases)
    return report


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
    print(json.dumps(dict(planned=len(study()["order"]), verified=len(rows), groups=results(rows)), indent=2))
