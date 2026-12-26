"""Frozen synthetic block-policy ablation. One new process per task, no API calls."""
import argparse
import json
import os
from collections import Counter, defaultdict
from math import prod
from multiprocessing import get_context
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from benchmarks.evaluate_backend import rotate
from benchmarks.evaluate_triton import BUDGET, CONTRACT, PUBLIC, TIMING, contrast, run_case, suite, verify_direct
from kernelagent.agent.search import search_budget
from kernelagent.benchmarking.experiment import load_object, save_result
from kernelagent.benchmarking.quality import SHIFT, measurement_quality
from kernelagent.benchmarking.rounds import NOISE_MULTIPLIER
from kernelagent.evidence.verify import open_source_evidence
from kernelagent.optimization.fusion import BLOCKS
from kernelagent.runtime.inductor import policy
from kernelagent.runtime.trials import all_faster, pilot_protocol


def study(adaptive=False, contract=CONTRACT):
    cases = {name: task for name, task in suite() if name in (*PUBLIC, "reduce", "strided")}
    for name, body, arity, dtype, width in (
        ("pearl", "t=(x-y).relu(); return (t*t+x)*0.75", 2, "float16", 4099),
        ("jade", "t=x.abs()+0.75; return (x/t+t).sigmoid()", 1, "float32", 32771),
        ("onyx", "t=(x*y+z).abs(); return t*y-t*0.125", 3, "float16", 1048583),
        ("opal", "t=(x+y).sigmoid(); return (t*x-y).abs()+t", 2, "float32", 262151),
    ):
        if not adaptive and name == "opal":
            continue
        params = ", ".join("xyz"[:arity])
        source = f"import torch\ndef {name}({params}):\n    {body}\n"
        scenes = [dict(name=label, seed=seed, args=[dict(shape=[width-offset], dtype=dtype, device="cuda")
                                                    for _ in range(arity)])
                  for label, seed, offset in (("visible", 7, 0), ("selection", 11, 127), ("final", 131, 251))]
        cases[name] = dict(source=source, entry=name, expected=True, held=True,
                           settings=dict(TIMING, scenarios=scenes[:2], final=scenes[-1]))
    limits, plans, _ = search_budget(cases["gate"]["settings"], 2, None, None, "feedback")
    budget = dict(BUDGET, max_candidates=2, compile_budget=plans, pair_budget=limits["pair_budget"])
    budgets = {"single": BUDGET, "fixed": budget, "feedback": budget}
    if adaptive:
        cases = {k:cases[k] for k in ("gate", "pearl", "jade", "onyx", "opal")}
        budgets = {"single": BUDGET, "calibrated": dict(BUDGET, calibrate=True), "feedback": budget}
    order = [[name, repeat, mode] for i, name in enumerate(cases)
             for repeat in range(3 if adaptive or name == "gate" else 1) for mode in rotate(list(budgets), i+repeat)]
    protocol = dict(pilot=pilot_protocol(TIMING)) if adaptive else dict(fixed=[256, 512])
    return dict(cases=cases, order=order, budgets=budgets, blocks=list(BLOCKS), **protocol,
                noise=NOISE_MULTIPLIER, shift=SHIFT, contract=contract)


def execute(root, label, task, budget, cache):
    for key in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
        os.environ[key] = str(Path(cache).resolve()/key[:2])
    return run_case(root, label, task, budget)


def rows(root, collect=False, adaptive=False):
    path = root/"suite.json"
    contract = load_object(path)["contract"] if path.exists() else CONTRACT
    if contract not in range(13 if adaptive else 12, CONTRACT+1):
        raise ValueError("unsupported study contract")
    frozen = study(adaptive, contract)
    if collect and not root.exists():
        root.mkdir(parents=True)
        save_result(path, frozen)
    if load_object(path) != frozen:
        raise ValueError("workload, budget or policy changed")
    runs = set()
    machine = None
    for name, repeat, mode in frozen["order"]:
        label = f"{name}-{repeat}-{mode}"
        task = frozen["cases"][name]
        budget = dict(frozen["budgets"][mode], kernel_search="single" if mode == "calibrated" else mode)
        archive = root/(label+".zip")
        if collect and not archive.exists():
            if contract != CONTRACT:
                raise ValueError("legacy studies are replay-only; use a new directory")
            with TemporaryDirectory(dir=root) as cache, get_context("spawn").Pool(1) as pool:
                pool.apply(execute, (root, label, task, budget, cache))
        with open_source_evidence(archive) as (folder, proof):
            s = load_object(folder/"summary.json")
            plan = load_object(folder/"plan.json")["result"]
            spec = policy("triton", budget["expected_calls"], budget["compile_budget"], version=contract-5,
                          kernel_search=budget["kernel_search"], calibrate=budget.get("calibrate", False))
            env = (s["runtime"], plan["environment"])
            if (proof["run_id"] in runs or s["entry"] != task["entry"] or load_object(folder/"input-spec.json") != task["settings"]
                    or (folder/"original.py").read_text("utf8") != task["source"] or plan["compiler"] != spec
                    or s["contract"] != frozen["contract"] or s["costs"]["models"]["model_calls"]
                    or any(s["limits"][key] != budget[key] for key in ("max_candidates", "pair_budget"))
                    or machine and env != machine):
                raise ValueError(f"duplicate or inconsistent experiment: {label}")
            runs.add(proof["run_id"])
            machine = env
            yield name, repeat, mode, task["expected"], s


def summarize(records, *, verbose=False):
    totals = defaultdict(Counter)
    gains = defaultdict(list)
    thresholds = defaultdict(list)
    for name, repeat, mode, supported, s in records:
        trials = s["attempts"]
        winner = next((t for t in trials if t["candidate_id"] == s["selected"]), None)
        direct = trials[-1].get("direct") if trials else None
        ratio = min(m["speedup"] for m in winner["measurements"].values()) if winner else None
        runs = totals[mode]
        gains[mode].append(ratio if winner else 1)
        wall = s["search_wall_ms"]
        if wall is None:
            runs["unknown_search"] += 1
        else:
            runs.update(known_search=1, known_search_ms=wall)
        if pilot := s.get("pilot"):
            runs.update(pilot_pairs=pilot["pairs"], pilot_ms=pilot["wall_ms"])
            runs[f"pilot_{pilot['selected'] or 'failed'}"] += 1
        if trials and (row := trials[0]["measurements"].get("visible")):
            aa = [p for p in row["pairs"] if p["order"] == ["baseline", "baseline"]]
            runs.update(aa_stable=int(measurement_quality(aa)["status"] == "stable"), measured=1,
                        visible_stable=int(row["quality"]["status"] == "stable"))
            thresholds[mode].append(row["threshold_ms"])
            runs.update({"issue_"+kind:1 for kind in {i["kind"] for i in row["quality"]["issues"]}})
        runs.update(process_ms=s["elapsed_current_process_ms"], generation_ms=s["compiler"]["generation_ms"],
                    model_calls=s["costs"]["models"]["model_calls"], plans=s["compiler"]["plans"],
                    jit_ms=sum(c["execution"].get("jit_ms", 0) for t in trials for c in t["correctness"].values()),
                    direct_stable=int(bool(direct and direct.get("quality", {}).get("status") == "stable")))
        runs.update(tasks=1, supported=int(supported), generated=int(bool(trials)), trials=len(trials),
                    continued=int(len(trials)>1), pairs=s["completed_pairs"], unused=s["remaining_budget"],
                    recommended=int(bool(winner)), incorrect=int(bool(winner) and (
                        not all_faster(winner["measurements"]) or s["final_validation"]["status"] != "passed")),
                    pair_wall_ms=s["costs"]["gpu_wall_ms"],
                    prepare_ms=s["compiler"]["prepare_ms"], direct_pairs=s["compiler"]["direct_pairs"],
                    direct=int(bool(direct)), improved=int(bool(direct and "verdict" in direct and all_faster({"direct":direct}))))
        for trial, fact in zip(trials, s["feedback"], strict=True):
            check = trial["correctness"]["visible"]
            runs.update(["visible_"+fact["outcome"]])
            runs.update(compiled=int("binary" in check["execution"]), correct=int(check["passed"]),
                        all_checked=int(all(c["passed"] for c in trial["correctness"].values())),
                        stable=int(bool(trial["measurements"]) and all(
                            r["quality"]["status"] == "stable" for r in trial["measurements"].values())))
        runs.update([s["stop"]])
        if verbose:
            print(name, repeat, mode, [f["block"] for f in s["feedback"]], s["stop"], s["completed_pairs"],
                  "direct", direct and direct.get("speedup"), "winner", s["selected"], ratio, flush=True)
    for mode, values in gains.items():
        runs = totals[mode]
        runs["geomean_keep_one"] = prod(values)**(1/len(values))
        runs["median_threshold_ms"] = median(thresholds[mode]) if thresholds[mode] else None
        runs.setdefault("unknown_search", 0)
        runs.setdefault("known_search", 0)
        runs.setdefault("known_search_ms", None)
        runs["search_ms"] = None if runs["unknown_search"] else runs["known_search_ms"]
    return totals


def report(root, collect, reference, adaptive=False):
    print(json.dumps(summarize(rows(root, collect, adaptive), verbose=True), indent=2))
    path = root/"reference.json"
    if reference or path.exists():
        with open_source_evidence(root/"gate-0-single.zip") as (folder, _):
            summary = load_object(folder/"summary.json")
            if reference and not path.exists():
                save_result(path, contrast(folder, summary))
            stats = verify_direct(load_object(path), load_object(folder/"plan.json")["result"], summary)
            for label, row in stats.items():
                print("separate reference", label, row["speedup"], row["quality"]["status"], row["verdict"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--adaptive", action="store_true", help="three rotations of baseline, calibration and feedback")
    parser.add_argument("--reference", action="store_true", help="also measure a separate gate control with Inductor")
    args = parser.parse_args()
    if args.reference and args.replay:
        parser.error("replay never executes a reference")
    report(args.root, not args.replay, args.reference, args.adaptive)
