"""Compare like-for-like source runs and probe timing boundaries separately."""

import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter

from .experiment import load_object, save_result
from .pair import execution_lock
from .source_search import FASTER, SLOWER
from .source_task import sysinfo, verify_source_evidence


def summarize_runs(bundles):
    if len(bundles) < 3:
        raise ValueError("calibration requires at least three independent source runs")
    ids = []
    scenarios = defaultdict(list)
    for directory in bundles:
        proof = verify_source_evidence(directory)
        summary = load_object(directory / "summary.json")
        if proof.get("attempts") != 1 or summary["reused_pairs"]:
            raise ValueError("calibration requires one measured candidate per fresh, independent run")
        (trial,) = summary["attempts"]
        conditions = {key: summary[key] for key in ("entry", "source_sha256", "inputs_sha256", "runtime")}
        conditions.update({key: trial[key] for key in ("candidate_id", "candidate_sha256")})
        conditions["timing"] = {key: summary["inputs"][key] for key in ("warmup", "samples", "block_size", "rounds", "rtol", "atol")}
        if not ids:
            reference = conditions
        elif conditions != reference or proof["run_id"] in ids:
            raise ValueError("calibration inputs, code, environment, timing or run identity differ")
        if set(trial["measurements"]) != {case["name"] for case in summary["inputs"]["scenarios"]}:
            raise ValueError(f"calibration run lacks measured scenarios: {proof['run_id']}")
        ids.append(proof["run_id"])
        for label, measured in trial["measurements"].items():
            scenarios[label].append({"run_id": proof["run_id"], **{key: measured[key] for key in
                ("baseline_ms", "candidate_ms", "threshold_ms", "speedup", "deltas_ms", "verdict")},
                "median_delta_ms": median(measured["deltas_ms"])})

    return {"conditions": reference, "run_ids": ids, "scenarios": {
        label: {"verdict": ("候选稳定更快" if all(row["verdict"] == FASTER for row in rows) else
                           "候选稳定更慢" if all(row["verdict"] == SLOWER for row in rows) else "跨运行收益未确认"),
                "runs": rows} for label, rows in scenarios.items()}}


def profile_timing(bundle, output):
    import torch

    from .source_runtime import load_entry, materialize_cases

    verify_source_evidence(bundle)
    summary = load_object(bundle / "summary.json")
    (trial,) = summary["attempts"]
    settings = summary["inputs"]
    raw = load_object(bundle / "input-spec.json")
    paths = {"baseline": bundle / "original.py", "candidate": bundle / trial["folder"] / "candidate.py"}
    functions = {role: load_entry(path.read_bytes().decode("utf-8"), path, summary["entry"]) for role, path in paths.items()}
    output.mkdir(parents=True, exist_ok=False)
    repeats = settings["block_size"]
    result = {"source_run_id": summary["run_id"], "calls_per_block": repeats, "wall_blocks": settings["samples"],
              "profile_blocks": 1, "warmup_calls": settings["warmup"], "scenarios": {}}
    with execution_lock(Path.home() / ".kernalagent/gpu-benchmark.lock"), torch.no_grad():
        result["runtime"] = sysinfo()
        cases, _ = materialize_cases(settings, raw, include_references=False)
        for case, inputs, _ in cases:
            device = next(arg.device for arg in inputs if isinstance(arg, torch.Tensor) and arg.is_cuda)
            stream = torch.cuda.current_stream(device)
            scene = result["scenarios"][case["name"]] = {}
            for role, fn in functions.items():
                for _ in range(settings["warmup"]):
                    fn(*inputs)
                stream.synchronize()
                wall = []
                for _ in range(settings["samples"]):
                    start = perf_counter()
                    for _ in range(repeats - 1):
                        fn(*inputs)
                    last = fn(*inputs)
                    stream.synchronize()
                    wall.append((perf_counter() - start) * 1e6)
                    del last
                name = f"{case['name']}-{role}.json.gz"
                activity = torch.profiler.ProfilerActivity
                with torch.profiler.profile(activities=[activity.CPU, activity.CUDA]) as capture:
                    with torch.profiler.record_function("kernalagent.submit_block"):
                        for _ in range(repeats - 1):
                            fn(*inputs)
                        last = fn(*inputs)
                    stream.synchronize()
                    del last
                capture.export_chrome_trace(str(output / name))
                with gzip.open(output / name, "rt", encoding="utf-8") as file:
                    events = json.load(file)["traceEvents"]
                lanes = defaultdict(list)
                for event in events:
                    if event.get("cat") == "kernel":
                        lanes[event["pid"], event["tid"]].append(event)
                gaps = []
                for lane in lanes.values():
                    lane.sort(key=lambda event: event["ts"])
                    gaps.extend(b["ts"] - (a["ts"] + a["dur"]) for a, b in zip(lane, lane[1:]))
                kernels = [event for lane in lanes.values() for event in lane]
                launches = [event for event in events if event.get("cat") in ("cuda_runtime", "cuda_driver") and "launchkernel" in event["name"].lower()]
                submit = next(event for event in events if event["name"] == "kernalagent.submit_block" and event["ph"] == "X")
                scene[role] = {"trace": name, "untraced_wall_block_us": wall, "wall_median_us_per_call": median(wall) / repeats,
                               "profile_cpu_submit_block_us": submit["dur"], "profile_launch_calls": len(launches),
                               "profile_kernel_count": len(kernels), "profile_kernel_sum_us": sum(event["dur"] for event in kernels),
                               "profile_max_kernel_gap_us": max(gaps, default=None)}
    save_result(output / "profile.json", result)
    return result
