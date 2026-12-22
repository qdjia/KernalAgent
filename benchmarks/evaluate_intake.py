"""Run the frozen intake benchmark in a fresh, dedicated CUDA process."""

import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4

import torch

from intake_cases import DEV, BLIND, NEGATIVE, program
from kernelagent.benchmarking.experiment import load_object, save_result
from kernelagent.analysis.inference import resolve
from kernelagent.runtime.intake import probe
from kernelagent.runtime.inputs import load_entry, validate_inputs
from kernelagent.evidence.artifacts import publish_study
from kernelagent.workbench.service import Workbench
from kernelagent.workbench.worker import run


def reference(shape):
    if isinstance(shape, float):
        return {"scalar": shape}
    if isinstance(shape, str):
        index = {"high": 32, "distribution": "index"} if shape == "int64" else {}
        return {"shape": [5, 32], "dtype": shape, "device": "cuda", **index}
    return {"shape": list(shape), "dtype": "float32", "device": "cuda"}


def evaluate(root):
    root.mkdir(parents=True, exist_ok=True)
    service = Workbench(root)
    torch.zeros(1, device="cuda")
    path_metrics = root / "metrics.json"
    results = load_object(path_metrics) if path_metrics.exists() else {}
    for name, case in {**DEV, **BLIND, **NEGATIVE}.items():
        target = root / f"{name}.zip"
        if name in results:
            if results[name].get("success"):
                publish_study(service.run_dir(results[name]["run_id"]), target)
            continue
        if target.exists():
            raise FileExistsError(target)
        negative = name in NEGATIVE
        if negative:
            syntax, constraints = case
            syntax = "import torch\n" + syntax
        else:
            syntax, constraints = program(case), {}
        row = results[name] = {"negative": negative, "blind": name in BLIND, "success": False}
        uid = uuid4().hex
        try:
            start = perf_counter()
            fn = resolve(syntax)
            row.update(entry=fn.name, entry_ms=(perf_counter() - start) * 1000)
            if not negative:
                path = root / f"{name}.py"
                path.write_text(syntax, encoding="utf8")
                function = load_entry(syntax, path, fn.name)
                for strategy in ("manual", "naive"):
                    args = [reference(shape if strategy == "manual" else (5, 32)) for shape in case[2]]
                    spec = {"name": "probe", "args": args, "seed": 71}
                    validate_inputs({"scenarios": [spec]}, syntax, fn.name)
                    row[strategy] = probe(function, path, spec)
            # This process is the worker. Avoid a second concurrent background worker.
            with patch("kernelagent.workbench.service.subprocess.Popen"):
                job = service.submit_source(
                    uid, "operator.py", syntax, None, None, "measure", "rules", constraints=constraints
                )
            torch.cuda.reset_peak_memory_stats()
            started = perf_counter()
            run(root, uid, job["attempt"])
            row.update(wall_ms=(perf_counter() - started)*1000, peak_bytes=torch.cuda.max_memory_allocated())
            folder = service.run_dir(uid)
            state = service.status(uid)
            if state["status"] != "finished":
                row["error"] = state["job"]["error"]
            else:
                summary = load_object(folder / "summary.json")
                intake = summary["intake"]
                profiles = load_object(folder / "profile.json")["result"]
                graph = summary["selection"]["analysis"]["visible"]
                row.update(
                    success=True,
                    complete=graph["complete"],
                    coverage=graph["coverage"],
                    opportunities=[item["kind"] for item in graph["opportunities"]],
                    model_calls=summary["costs"]["models"]["model_calls"],
                    hotspot=any(r["kernel_count"] for p in profiles for r in p["rows"]),
                    candidates=len(summary["attempts"]),
                    recommended=summary["recommended"],
                    intake=intake,
                    pairs=summary["completed_pairs"],
                )
                row["run_id"] = uid

        except (ValueError, SyntaxError) as exc:
            row["error"] = str(exc)
        print(name, row["success"], row.get("error", ""), flush=True)
        save_result(path_metrics, results)
        if row["success"]:
            publish_study(folder, target)
    return results


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
