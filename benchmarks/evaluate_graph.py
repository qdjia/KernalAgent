"""Frozen structural references, offline A/B/C replay and optional profiler overhead diagnostic."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4

from intake_cases import DEV, program
from kernalagent.benchmarking.experiment import load_object, save_result
from kernalagent.benchmarking.pair import execution_lock
from kernalagent.analysis.graph import analyze
from kernalagent.optimization.rules import find_rewrites
from kernalagent.runtime.inputs import inputs_for, load_entry, profile_entry
from kernalagent.evidence.verify import open_source_evidence
from kernalagent.evidence.artifacts import publish_study
from kernalagent.workbench.service import REPO, Workbench
from kernalagent.workbench.worker import run


# Required structural class, prohibited classes, manually nominated ATen region.
# These are partial references, not labels of attainable speedup.
CASES = {
    "activation": (program(DEV["activation"]), "pointwise", ["reuse"], ["tanh", "mul"]),
    "gate": (program(DEV["gate"]), "pointwise", ["reuse"], ["sigmoid", "mul"]),
    "pipeline": (program(DEV["pipeline"]), "epilogue", ["reuse"], ["add", "silu"]),
    "reduce": (program(DEV["reduce"]), "reduction", ["reuse"], ["mean"]),
    "weighted": (program(DEV["weighted"]), "reduction", ["reuse"], ["mean"]),
    "repeat": ("def compute(x): return x.sigmoid()+x.sigmoid()", "reuse", [], ["sigmoid"]),
    "copy": ("def compute(x): return x.transpose(0,1).contiguous()", "layout", ["reuse"], ["clone"]),
    "repair": (program(DEV["repair"]), "layout", ["reuse"], ["clone"]),
    "view": ("def compute(x): return x.transpose(0,1)", None, [], []),
    "shared": ("def compute(x):\n    y=x.sigmoid()\n    return y+x, y*x", None, [], []),
    "exposed": ("def compute(x):\n    y=x.tanh()\n    return y,y*x", None, [], []),
    "matrix": (program(DEV["product"]), None, [], []),
    "masked": (program(DEV["mask"]), None, [], []),
    "scaled_x": ("def compute(x,y): return x.sin()*x,y.cos()*y", "pointwise", ["reuse"], ["sin"]),
    "scaled_y": ("def compute(x,y): return x.sin()*x,y.cos()*y", "pointwise", ["reuse"], ["cos"]),
    "strategies": (
        (REPO / "examples/source/competing_softmax.py").read_text(),
        "reduction",
        ["reuse"],
        ["amax", "sum"],
    ),
    # Additional generalization examples. Never treated as blind accuracy data.
    "distance": ("def compute(a,b): return (a-b).abs().tanh()", "pointwise", ["reuse"], ["abs", "tanh"]),
    "pool": ("def compute(x): return x.amax(-1,True).sigmoid()", "reduction", ["reuse"], ["amax"]),
    "cast": ("def compute(x): return x.half()+x.half()", "reuse", [], ["_to_copy"]),
    "unequal": ("def compute(x,y): return x.tanh(),y.tanh()", None, [], []),
}


def cases():
    for name, (source, required, forbidden, target) in CASES.items():
        constraints = {}
        if name.startswith("scaled_"):
            constraints = {k: {"shape": [1024, 2048] if name.endswith(k) else [8, 32]} for k in "xy"}
        yield name, dict(source=source, constraints=constraints, required=required, forbidden=forbidden, target=target)


def collect(root):
    import torch

    root.mkdir(parents=True, exist_ok=True)
    suite = dict(cases())
    path = root / "suite.json"
    if path.exists():
        if load_object(path) != suite:
            raise ValueError("graph suite changed")
    else:
        save_result(path, suite)
    service = Workbench(root)
    for name, case in suite.items():
        cost = root / f"{name}.json"
        target = root / f"{name}.zip"
        if cost.exists():
            saved = load_object(cost)
            if "run_id" in saved:
                publish_study(service.run_dir(saved["run_id"]), target)
            continue
        if target.exists():
            raise FileExistsError(target)
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        uid = uuid4().hex
        with patch("kernalagent.workbench.service.subprocess.Popen"):
            job = service.submit_source(
                uid, "op.py", case["source"], None, None, "find regions", constraints=case["constraints"]
            )
        run(root, uid, job["attempt"])
        timing = dict(run_id=uid, wall_ms=(perf_counter() - start)*1000, peak_bytes=torch.cuda.max_memory_allocated())
        state = service.status(uid)
        print(name, state["status"], state["job"]["error"], flush=True)
        if state["status"] == "finished":
            save_result(cost, timing)
            publish_study(service.run_dir(uid), target)
        else:
            save_result(root / f"{name}.json", state)


def compare(bundle, case):
    summary = load_object(bundle / "summary.json")
    profile = load_object(bundle / "profile.json")["result"][0]
    source = (bundle / "original.py").read_bytes().decode()
    if source != case["source"] or summary["intake"]["request"]["constraints"] != case["constraints"]:
        raise ValueError("suite and experiment differ")
    catalog = summary["selection"]
    scene = catalog["analysis"]["visible"]
    by_node = {r["node"]: r["operator"].split(".")[1] for r in profile["rows"]}
    hot = [by_node[r["node"]] for r in profile["rows"] if r["cuda_us"]]
    regions = scene["opportunities"]
    kinds = [r["kind"] for r in regions]
    target = set(case["target"])
    region_ops = [{by_node[k] for k in r["affected"]} for r in regions]
    required = case["required"]
    return dict(
        run=summary["run_id"],
        complete=scene["complete"],
        coverage=scene["coverage"],
        rules=[r.id for r in find_rewrites(source, summary["entry"])],
        hotspots=hot[:3],
        kinds=kinds,
        supported=[r["kind"] for r in regions if r["confidence"] == "observed"],
        required=required,
        hit=required in kinds if required else not kinds,
        category_hits=[required in kinds[:k] for k in (1, 3)] if required else None,
        forbidden=sorted(set(kinds) & set(case["forbidden"])),
        first=kinds[0] if kinds else None,
        target=case["target"],
        hotspot_hits=[bool(target.intersection(hot[:k])) for k in (1, 3)] if target else None,
        region_hits=[any(ops & target for ops in region_ops[:k]) for k in (1, 3)] if target else None,
        candidates=len(catalog["eligible"]),
        pairs=summary["completed_pairs"],
        recommended=summary["recommended"],
        calls=summary["costs"]["models"]["model_calls"],
        capture_ms=profile["capture_ms"],
    )


def replay(root):
    suite = load_object(root / "suite.json")
    if suite != dict(cases()):
        raise ValueError("frozen labels or source differ")
    results = {}
    for name, case in suite.items():
        archive = root / f"{name}.zip"
        if not archive.exists():
            results[name] = {"error": load_object(root / f"{name}.json")["job"]["error"]}
            continue
        with open_source_evidence(archive) as (bundle, _):
            results[name] = compare(bundle, case)
    save_result(root / "comparison.json", results)
    good = [row for row in results.values() if "error" not in row]
    positive = [row for row in good if row["required"]]
    negative = [row for row in good if not row["required"]]
    totals = dict(
        tasks=len(results),
        completed=len(good),
        complete_graphs=sum(r["complete"] for r in good),
        rules=sum(bool(r["rules"]) for r in good),
        with_hotspots=sum(bool(r["hotspots"]) for r in good),
        discovery=sum(bool(r["kinds"]) for r in good),
        observed=sum(bool(r["supported"]) for r in good),
        positive=len(positive),
        missed=sum(not r["hit"] for r in positive),
        negative=len(negative),
        false_positive=sum(not r["hit"] for r in negative),
        forbidden=sum(bool(r["forbidden"]) for r in good),
        strategies=sum(bool(r["candidates"]) for r in good),
        paired=sum(bool(r["pairs"]) for r in good),
        recommended=sum(r["recommended"] for r in good),
        model_calls=sum(r["calls"] for r in good),
    )
    for key in ("hotspot_hits", "region_hits", "category_hits"):
        labels = [r[key] for r in good if r[key]]
        totals[key] = {"top1": sum(a for a, b in labels), "top3": sum(b for a, b in labels), "n": len(labels)}
    for group in ("all", "kernel"):
        totals[group] = {
            k: sum(r["coverage"][group][k] or 0 for r in good) for k in ("count", "linked", "us", "linked_us")
        }
    save_result(root / "totals.json", totals)
    print(totals)
    for name, row in results.items():
        print(name, row.get("error") or (row["hit"], row["kinds"], row["hotspots"], row["pairs"]))


def overhead(root):
    """Counterbalanced diagnostic only. Neither arm is a benchmark."""
    import torch

    results = []
    with torch.no_grad(), execution_lock(Path.home() / ".kernalagent/gpu-benchmark.lock"):
        for name in ("pipeline", "weighted", "copy", "repeat"):
            with open_source_evidence(root / f"{name}.zip") as (bundle, _):
                summary = load_object(bundle / "summary.json")
                path = bundle / "original.py"
                source = path.read_bytes().decode()
                fn = load_entry(source, path, summary["entry"])
                case = summary["inputs"]["scenarios"][0]
                inputs, _ = inputs_for(case)
                fn(*inputs)
                for i in range(5):
                    for graph in (bool(i % 2), not i % 2):
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        start = perf_counter()
                        profile = profile_entry(fn, path, inputs, graph=graph)
                        elapsed = (perf_counter() - start) * 1000
                        peak = torch.cuda.max_memory_allocated()
                        start = perf_counter()
                        if graph:
                            profile["name"] = "visible"
                            for j, row in enumerate(profile["rows"], 1):
                                row["id"] = f"visible/op-{j}"
                                row["expression"] = source.splitlines()[row["line"] - 1].strip()
                            analyze(profile, case, [], source.splitlines())
                        analysis = (perf_counter() - start) * 1000 if graph else 0
                        if i:
                            results.append(
                                dict(
                                    name=name, round=i, graph=graph, profile_ms=elapsed, analysis_ms=analysis, peak=peak
                                )
                            )
                del inputs
    save_result(root / "overhead.json", results)
    for graph in (False, True):
        print(
            graph,
            {
                key: median(r[key] for r in results if r["graph"] == graph)
                for key in ("profile_ms", "analysis_ms", "peak")
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--overhead", action="store_true")
    args = parser.parse_args()
    if not args.replay:
        collect(args.root)
    replay(args.root)
    if args.overhead:
        overhead(args.root)
