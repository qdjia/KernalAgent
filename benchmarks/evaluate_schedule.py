"""Frozen synthetic block-policy ablation. One new process per task, no API calls."""
import argparse
import json
import os
from collections import Counter
from math import prod
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.evaluate_backend import rotate
from benchmarks.evaluate_triton import BUDGET, PUBLIC, TIMING, contrast, run_case, suite, verify_direct
from kernelagent.benchmarking.experiment import load_object, save_result
from kernelagent.benchmarking.quality import SHIFT
from kernelagent.benchmarking.rounds import NOISE_MULTIPLIER
from kernelagent.evidence.verify import open_source_evidence
from kernelagent.optimization.fusion import BLOCKS
from kernelagent.runtime.inductor import policy
from kernelagent.runtime.trials import all_faster


def study():
    cases = {name: task for name, task in suite() if name in (*PUBLIC, "reduce", "strided")}
    for name, body, arity, dtype, width in (
        ("pearl", "t=(x-y).relu(); return (t*t+x)*0.75", 2, "float16", 4099),
        ("jade", "t=x.abs()+0.75; return (x/t+t).sigmoid()", 1, "float32", 32771),
        ("onyx", "t=(x*y+z).abs(); return t*y-t*0.125", 3, "float16", 1048583),
    ):
        params = ", ".join("xyz"[:arity])
        source = f"import torch\ndef {name}({params}):\n    {body}\n"
        scenes = [dict(name=label, seed=seed, args=[dict(shape=[width-offset], dtype=dtype, device="cuda")
                                                    for _ in range(arity)])
                  for label, seed, offset in (("visible", 7, 0), ("selection", 11, 127), ("final", 131, 251))]
        cases[name] = dict(source=source, entry=name, expected=True, held=True,
                           settings=dict(TIMING, scenarios=scenes[:2], final=scenes[-1]))
    budget = dict(BUDGET, max_candidates=2, compile_budget=2, pair_budget=15*TIMING["rounds"])
    budgets = {"single": BUDGET, "fixed": budget, "feedback": budget}
    order = [[name, repeat, mode] for i, name in enumerate(cases)
             for repeat in range(3 if name == "gate" else 1) for mode in rotate(list(budgets), i+repeat)]
    return dict(cases=cases, order=order, budgets=budgets, blocks=list(BLOCKS), fixed=[256,512],
                noise=NOISE_MULTIPLIER, shift=SHIFT, contract=12)


def execute(root, label, task, budget, cache):
    for key in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
        os.environ[key] = str(Path(cache).resolve()/key[:2])
    return run_case(root, label, task, budget)


def rows(root, collect=False):
    frozen = study()
    path = root/"suite.json"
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
        budget = dict(frozen["budgets"][mode], kernel_search=mode)
        archive = root/(label+".zip")
        if collect and not archive.exists():
            with TemporaryDirectory(dir=root) as cache, get_context("spawn").Pool(1) as pool:
                pool.apply(execute, (root, label, task, budget, cache))
        with open_source_evidence(archive) as (folder, proof):
            s = load_object(folder/"summary.json")
            plan = load_object(folder/"plan.json")["result"]
            spec = policy("triton", budget["expected_calls"], budget["compile_budget"], version=7, kernel_search=mode)
            env = (s["runtime"], plan["environment"])
            if (proof["run_id"] in runs or s["entry"] != task["entry"] or s["inputs"] != task["settings"]
                    or (folder/"original.py").read_text("utf8") != task["source"] or plan["compiler"] != spec
                    or s["contract"] != frozen["contract"] or s["costs"]["models"]["model_calls"]
                    or any(s["limits"][key] != budget[key] for key in ("max_candidates", "pair_budget"))
                    or machine and env != machine):
                raise ValueError(f"duplicate or inconsistent experiment: {label}")
            runs.add(proof["run_id"])
            machine = env
            yield name, repeat, mode, task["expected"], s


def report(root, collect, reference):
    totals = {mode: Counter() for mode in study()["budgets"]}
    gains = {mode: [] for mode in totals}
    for name, repeat, mode, supported, s in rows(root, collect):
        trials = s["attempts"]
        winner = next((t for t in trials if t["candidate_id"] == s["selected"]), None)
        direct = trials[-1].get("direct") if trials else None
        ratio = min(m["speedup"] for m in winner["measurements"].values()) if winner else None
        runs = totals[mode]
        gains[mode].append(ratio if winner else 1)
        runs.update(end_to_end_ms=s["elapsed_current_process_ms"], generation_ms=s["compiler"]["generation_ms"],
                    model_calls=s["costs"]["models"]["model_calls"], plans=s["compiler"]["plans"],
                    jit_ms=sum(c["execution"].get("jit_ms", 0) for t in trials for c in t["correctness"].values()),
                    direct_stable=int(bool(direct and direct.get("quality", {}).get("status") == "stable")))
        runs.update(tasks=1, supported=int(supported), generated=int(bool(trials)), trials=len(trials),
                    continued=int(len(trials)>1), pairs=s["completed_pairs"], unused=s["remaining_budget"],
                    recommended=int(bool(winner)), incorrect=int(bool(winner) and (
                        not all_faster(winner["measurements"]) or s["final_validation"]["status"] != "passed")),
                    search_ms=s["search_wall_ms"], pair_wall_ms=s["costs"]["gpu_wall_ms"],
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
        print(name, repeat, mode, [f["block"] for f in s["feedback"]], s["stop"], s["completed_pairs"],
              "direct", direct and direct.get("speedup"), "winner", s["selected"], ratio, flush=True)
    for mode, values in gains.items():
        totals[mode]["geomean_keep_one"] = prod(values)**(1/len(values))
    print(json.dumps(totals, indent=2))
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
    parser.add_argument("--reference", action="store_true", help="also measure a separate gate control with Inductor")
    args = parser.parse_args()
    if args.reference and args.replay:
        parser.error("replay never executes a reference")
    report(args.root, not args.replay, args.reference)
