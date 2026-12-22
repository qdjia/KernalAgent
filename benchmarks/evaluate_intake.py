"""Run the frozen intake benchmark in a fresh, dedicated CUDA process."""

import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4

import torch

from intake_cases import DEV, BLIND, NEGATIVE, program
from kernalagent.benchmarking.experiment import load_object, save_result
from kernalagent.analysis.inference import resolve
from kernalagent.runtime.intake import probe
from kernalagent.runtime.inputs import load_entry, validate_inputs
from kernalagent.evidence.artifacts import publish_study
from kernalagent.workbench.service import Workbench
from kernalagent.workbench.worker import run


def reference(shape):
    if isinstance(shape, float):
        return {"scalar": shape}
    if isinstance(shape, str):
        index = {"high": 32, "distribution": "index"} if shape == "int64" else {}
        return {"shape": [5, 32], "dtype": shape, "device": "cuda", **index}
    return {"shape": list(shape), "dtype": "float32", "device": "cuda"}


def evaluate(root):
    root.mkdir(parents=True, exist_ok=False)
    service = Workbench(root)
    torch.zeros(1, device="cuda")
    results = {}
    for name, case in {**DEV, **BLIND, **NEGATIVE}.items():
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
            with patch("kernalagent.workbench.service.subprocess.Popen"):
                job = service.submit_source(
                    uid, "operator.py", syntax, None, None, "measure", "rules", constraints=constraints
                )
            run(root, uid, job["attempt"])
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
                publish_study(folder, root / f"{name}.zip")
        except (ValueError, SyntaxError) as exc:
            row["error"] = str(exc)
        print(name, row["success"], row.get("error", ""), flush=True)
        save_result(root / "metrics.json", results)
    return results


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
