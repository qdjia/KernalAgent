"""Rotated, independent CUDA comparisons. The scripted mechanism tests run separately."""

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from statistics import geometric_mean
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4

from kernalagent.experiment import load_object, save_result
from kernalagent.source_task import open_source_evidence
from kernalagent.workbench import Workbench, export_source_zip
from kernalagent.workbench_worker import run


POLICIES = ("static", "staged", "feedback")
CASES = {
    "gate": "a = x.sigmoid() * x + x.sigmoid()\nb = x.tanh() * x.tanh()\nreturn a + b",
    "residual": "a = x + x.relu() * x.relu()\nb = x.abs() + x.abs()\nreturn a - b",
    "quantize": "a = x.half() * x.half()\nb = x.sigmoid() + x.sigmoid()\nreturn a.float() + b",
    "outputs": "a = x.tanh() + x.tanh()\nb = x.abs() * x.abs()\nreturn a, b",
    "dependent": "a = x.relu() + x.relu()\nb = a.sigmoid() * a.sigmoid()\nreturn a + b",
    "norm": "y = x - x.mean(-1, keepdim=True)\nreturn y / (y.abs() + y.abs() + 1)",
    "view": "return x.transpose(0, 1)",
    "short_budget": "return x.tanh() * x.tanh()",
}


def workload(name):
    def case(role, seed, rows):
        return dict(name=role, seed=seed, args=[dict(shape=[rows, 1024], dtype="float32", device="cuda")])

    spec = dict(scenarios=[case("visible", 71, 1024), case("selection", 72, 257)],
                final=case("final", 73, 63), warmup=20, samples=21, block_size=8, rounds=3)
    source = "import torch\n\ndef compute(x):\n    " + CASES[name].replace("\n", "\n    ") + "\n"
    return source, json.dumps(spec), 17 if name == "short_budget" else 36


def collect(root, rep):
    import torch

    service = Workbench(root)
    for name in CASES:
        source, inputs, budget = workload(name)
        for policy in POLICIES[rep:] + POLICIES[:rep]:
            label = f"{rep}-{name}-{policy}"
            uid = uuid4().hex
            torch.cuda.reset_peak_memory_stats()
            started = perf_counter()
            with patch("kernalagent.workbench.subprocess.Popen"):
                job = service.submit_source(uid, "op.py", source, inputs, "compute", "reduce whole-entry latency",
                                            search=policy, pair_budget=budget, max_candidates=2,
                                            execution_feedback=policy == "feedback")
            run(root, uid, job["attempt"])
            cost = dict(wall_ms=(perf_counter()-started)*1000, peak_bytes=torch.cuda.max_memory_allocated())
            state = service.status(uid)
            print(label, uid, state["status"], state["job"]["error"], flush=True)
            if state["status"] == "finished":
                (root / f"{label}.zip").write_bytes(export_source_zip(service.run_dir(uid)))
            else:
                cost["error"] = state["job"]["error"]
            save_result(root / f"{label}.json", cost)


def metrics(folder):
    s = load_object(folder / "summary.json")
    trials, choices, catalog = s["attempts"], s["choices"], s["selection"]
    feedback = [load_object(folder / t["folder"] / "feedback.json")["result"] for t in trials] if "freeze" in s else []
    winner = next((i for i, t in enumerate(trials, 1) if t["candidate_id"] == s["selected"]), None)
    return dict(run=s["run_id"], opportunities=sum(len(g["opportunities"]) for g in catalog["analysis"].values()),
                eligible=len(catalog["eligible"]), attempts=len(trials), stop=s["stop"],
                duplicates=sum(r["reason"] == "duplicate AST" for r in catalog["rejected"]),
                changed=sum(c["decision"]["static_first"] != c["candidate_id"] for c in choices if "decision" in c),
                combined=sum(r["strategy"] == "combine_reuse" for r in s.get("feedback", [])),
                outcomes=[t["outcome"] for t in trials], selected=s["selected"], winning_turn=winner,
                speedup=trials[winner-1]["score"] if winner else None, final=s["final_validation"]["status"],
                correct=sum(bool(t["correctness"]) and all(c["passed"] for c in t["correctness"].values()) for t in trials),
                measured=sum(bool(t["measurements"]) for t in trials),
                calls=s["costs"]["models"]["model_calls"], pairs=s["completed_pairs"],
                gpu_ms=s["costs"]["gpu_wall_ms"], feedback_ms=sum(r["processing_ms"] for r in feedback),
                trace_ms=sum(r["trace_ms"] for r in feedback), traces=sum("execution" in r["fact"] for r in feedback),
                reserved=s.get("freeze", {}).get("reserved", 0), released=s.get("released", 0))


def replay(root):
    results, runtime = {}, None
    for policy in POLICIES:
        group = results[policy] = {}
        for name in CASES:
            source, inputs, budget = workload(name)
            for rep in range(3):
                label = f"{rep}-{name}-{policy}"
                row = group[f"{rep}-{name}"] = load_object(root / f"{label}.json")
                if "error" in row:
                    continue
                with open_source_evidence(root / f"{label}.zip") as (folder, _):
                    p = load_object(folder / "plan.json")["result"]
                    runtime = runtime or p["runtime"]
                    if (p["runtime"] != runtime or p.get("search", "static") != policy or p["mode"] != "rules"
                            or p["limits"]["pair_budget"] != budget or p["limits"]["max_candidates"] != 2
                            or p.get("proposal") or p["generation"] != "graph-v1" or p["entry"] != "compute"
                            or (folder / "original.py").read_bytes() != source.encode()
                            or (folder / "input-spec.json").read_bytes() != inputs.encode()):
                        raise ValueError(f"workload changed: {label}")
                    row.update(metrics(folder))
    comparable = set.intersection(*({key for key, row in g.items() if "error" not in row} for g in results.values()))
    for policy, group in results.items():
        rows = [r for r in group.values() if "run" in r]
        speeds = [r["speedup"] for r in rows if r["selected"]]
        totals = "attempts correct measured duplicates changed combined calls pairs gpu_ms feedback_ms trace_ms traces wall_ms reserved released"
        print(policy, dict(completed=len(rows), tasks=len(group), multi=sum(r["attempts"] > 1 for r in rows),
                           **{k: sum(r[k] for r in rows) for k in totals.split()},
                           peak_bytes=max((r["peak_bytes"] for r in rows), default=None),
                           outcomes=dict(Counter(o for r in rows for o in r["outcomes"])),
                           winning_turn=dict(Counter(r["winning_turn"] for r in rows)),
                           conditional=geometric_mean(speeds) if speeds else None, comparable=len(comparable),
                           overall=geometric_mean(group[k]["speedup"] or 1 for k in sorted(comparable)) if comparable else None))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--rep", type=int, choices=range(3), help=argparse.SUPPRESS)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.rep is not None:
        collect(args.root, args.rep)
    elif args.replay:
        if replay(args.root) != load_object(args.root / "metrics.json"):
            raise ValueError("feedback metrics differ from archived trials")
    else:
        args.root.mkdir(parents=True, exist_ok=False)
        for index in range(3):
            subprocess.run([sys.executable, __file__, str(args.root), "--rep", str(index)], check=True)
        save_result(args.root / "metrics.json", replay(args.root))
