"""Paired whole-entry evaluation. No API. Originals are measured inside each A/A + A/B run."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4

from kernalagent.benchmarking.experiment import load_object, save_result
from kernalagent.studies.calibration import trace_bundle
from kernalagent.evidence.verify import open_source_evidence
from kernalagent.evidence.artifacts import publish_study
from kernalagent.workbench.service import REPO, Workbench
from kernalagent.workbench.worker import run


CASES = {
    "sigmoid": "compute(x):\n    return torch.sigmoid(x) * x + torch.sigmoid(x)",
    "half": "convert(x):\n    a = x.half()\n    b = x.half()\n    return a * b",
    "post": "compute(a, b, bias):\n    return torch.nn.functional.silu(a @ b + bias)",
    "two": "branches(x):\n    a = x.tanh() + x.tanh()\n    b = x.sigmoid() * x.sigmoid()\n    return a - b",
    "clones": "preserve(x):\n    return x.clone(), x.clone()",
    "view": "swap(x):\n    return x.transpose(0, 1)",
    "independent": "pair(z):\n    return z.tanh(), z.tanh()",
    "exp": "ratio(u):\n    p = torch.exp(u)\n    q = torch.exp(u)\n    return p / (q + 1)",
    "temporary": "project(m, w, offset):\n    h = torch.mm(m,w)\n    return offset + h",
    "reduce": "reduce(x):\n    return (x - x.mean(-1, keepdim=True)).abs()",
    "chain": "chain(x):\n    return x.tanh() * x.sigmoid()",
    "consumers": "split(x):\n    u = x.sigmoid()\n    return u+x, u*x",
    "roundtrip": "quantize(x):\n    return x.half().float()",
    "native": "normalize(x):\n    return x.softmax(-1)",
    "different": "mix(x,y):\n    return x.tanh()+y.tanh()",
    "bf16": "score(shared):\n    return (shared * shared) + (shared * shared)",
    "small": "rescale(signal):\n    return signal.relu() - signal.relu() * signal",
    "mixed": """mix(x):
    shifted = x - x.amax(dim=-1, keepdim=True)
    exp = shifted.exp()
    probs = exp / exp.sum(dim=-1, keepdim=True)
    return probs, x.sigmoid() + x.sigmoid()""",
    "strided": "fold(x):\n    return torch.abs(x) * torch.abs(x)",
}
POLICIES = ("rules", "local", "graph")


def suite():
    limits = {"bf16": {"shared": {"dtype": "bfloat16"}}, "small": {"signal": {"shape": [16, 128]}}}

    def scene(role, n):
        return dict(name=role, seed=n, args=[dict(shape=[n, 512], dtype="float32", device="cuda", layout="strided")])

    strided = json.dumps(dict(scenarios=[scene("visible", 1024), scene("selection", 256)], final=scene("final", 127)))
    for name, fragment in CASES.items():
        yield name, ("import torch\n\ndef " + fragment + "\n", strided if name == "strided" else None, limits.get(name))
    with open_source_evidence(REPO / "portfolio/source-rmsnorm/evidence.zip") as (folder, _):
        yield "transformers", (
            (folder / "original.py").read_bytes().decode(),
            (folder / "input-spec.json").read_bytes().decode(),
            None,
        )


def collect(root):
    import torch

    root.mkdir(parents=True, exist_ok=True)
    service = Workbench(root)
    for name, (source, inputs, constraints) in suite():
        for policy in POLICIES:
            uid = uuid4().hex
            label = f"{policy}-{name}"
            side = root / f"{label}.json"
            target = root / f"{label}.zip"
            if side.exists():
                saved = load_object(side)
                if "error" not in saved:
                    publish_study(service.run_dir(saved["run_id"]), target)
                continue
            if target.exists():
                raise FileExistsError(target)
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            with patch("kernalagent.workbench.service.subprocess.Popen"):
                job = service.submit_source(
                    uid,
                    "op.py",
                    source,
                    inputs,
                    None,
                    "reduce whole-entry latency",
                    generation=policy,
                    max_candidates=2,
                    constraints=constraints,
                )
            run(root, uid, job["attempt"])
            cost = dict(run_id=uid, wall_ms=(perf_counter() - start) * 1000, peak_bytes=torch.cuda.max_memory_allocated())
            state = service.status(uid)
            print(label, state["status"], state["job"]["error"], flush=True)
            if state["status"] != "finished":
                save_result(side, {**cost, "error": state["job"]["error"]})
                continue
            folder = service.run_dir(uid)
            save_result(side, cost)
            publish_study(folder, target)
            if policy == "graph" and name in ("sigmoid", "half", "post", "two"):
                with open_source_evidence(root / f"{label}.zip") as (sealed, _):
                    for trial in load_object(sealed / "summary.json")["attempts"]:
                        if trial["measurements"]:
                            key = trial["candidate_id"]
                            save_result(root / f"{name}-{key}-trace.json", trace_bundle(sealed, key))


def replay(root):
    results = {}
    conditions = {}
    for policy in POLICIES:
        rows = {}
        for name, (source, inputs, constraints) in suite():
            label = f"{policy}-{name}"
            row = rows[name] = load_object(root / f"{label}.json")
            if "error" in row:
                continue
            with open_source_evidence(root / f"{label}.zip") as (folder, _):
                summary = load_object(folder / "summary.json")
                plan = load_object(folder / "plan.json")["result"]
                frozen = [summary[key] for key in ("inputs_sha256", "runtime", "limits")]
                if (
                    plan["generation"] != policy + "-v1"
                    or conditions.setdefault(name, frozen) != frozen
                    or (folder / "original.py").read_bytes() != source.encode()
                    or (inputs and (folder / "input-spec.json").read_bytes() != inputs.encode())
                    or (not inputs and summary["intake"]["request"]["constraints"] != (constraints or {}))
                ):
                    raise ValueError(f"workload changed: {label}")
                c = summary["selection"]
                trials = summary["attempts"]
                row.update(
                    run=summary["run_id"],
                    auto=inputs is None,
                    generated=len(c["eligible"]),
                    opportunities=sum(len(s["opportunities"]) for s in c["analysis"].values()),
                    local=sum(i["origin"] == "local_generation" for i in c["eligible"]),
                    duplicates=sum(i["reason"] == "duplicate AST" for i in c["rejected"]),
                    filtered=len(c["rejected"]),
                    analysis_ms=c["analysis_ms"],
                    pairs=summary["completed_pairs"],
                    gpu_ms=summary["costs"]["gpu_wall_ms"],
                    calls=summary["costs"]["models"]["model_calls"],
                    selected=summary["selected"],
                    stop=summary["stop"],
                    independent=summary.get("final_validation", {}).get("status"),
                    outcomes=[t["outcome"] for t in trials],
                    speedups=[
                        min(m["speedup"] for m in t["measurements"].values()) for t in trials if t["measurements"]
                    ],
                )
        results[policy] = rows
        ok = [r for r in rows.values() if "run" in r]
        speeds = [s for r in ok for s in r["speedups"]]
        totals = "auto local generated duplicates filtered analysis_ms gpu_ms calls pairs wall_ms".split()
        print(
            policy,
            {
                "completed": [len(ok), len(rows)],
                **{key: sum(r[key] for r in ok) for key in totals},
                "opportunity_tasks": sum(bool(r["opportunities"]) for r in ok),
                "covered": sum(bool(r["generated"]) for r in ok),
                "peak_bytes": max((r["peak_bytes"] for r in ok), default=None),
                "measured": len(speeds),
                "worst_scene_min_median_max": (min(speeds), median(speeds), max(speeds)) if speeds else None,
                "outcomes": dict(Counter(o for r in ok for o in r["outcomes"])),
                "selected": [k for k, v in rows.items() if v.get("selected")],
                "final": dict(Counter(r["independent"] for r in ok)),
            },
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if not args.replay:
        collect(args.root)
    results = replay(args.root)
    metrics = args.root / "metrics.json"
    if args.replay:
        if results != load_object(metrics):
            raise ValueError("recorded results differ from verified trials")
    else:
        save_result(metrics, results)
