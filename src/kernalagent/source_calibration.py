"""Compare like-for-like source runs and probe timing boundaries separately."""

import gzip
import json
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import median

from .experiment import load_object, save_result
from .pair import execution_lock
from .source_search import FASTER, SLOWER
from .source_task import sysinfo, verify_source_evidence


def stable_verdict(verdicts):
    if all(verdict == FASTER for verdict in verdicts):
        return "候选稳定更快"
    if all(verdict == SLOWER for verdict in verdicts):
        return "候选稳定更慢"
    return "跨运行收益未确认"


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
        label: {"verdict": stable_verdict([row["verdict"] for row in rows]),
                "runs": rows} for label, rows in scenarios.items()}}


def gpu_snapshot():
    fields = "timestamp,pstate,temperature.gpu,clocks.sm,clocks.mem,power.draw,utilization.gpu"
    row = subprocess.check_output(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                                  text=True, timeout=5).splitlines()[0]
    return dict(zip(fields.split(","), [part.strip() for part in row.split(",")], strict=True))


def timing_trace_metrics(path):
    with gzip.open(path, "rt", encoding="utf-8") as file:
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
    annotations = [event for event in events if event.get("cat") == "user_annotation" and event["ph"] == "X"]
    submitted = [event["dur"] for event in annotations if event["name"] == "kernalagent.submit_block"]
    trace_blocks = []
    for block in (event for event in annotations if event["name"] == "kernalagent.block"):
        observed = [event for event in kernels if block["ts"] <= event["ts"] < block["ts"] + block["dur"]]
        trace_blocks.append({"kernel_count": len(observed), "kernel_sum_us": sum(event["dur"] for event in observed),
                             "kernel_span_us": (max(event["ts"] + event["dur"] for event in observed) -
                                                min(event["ts"] for event in observed)) if observed else None})
    return {"profile_submit_us_by_block": submitted, "profile_gpu_by_block": trace_blocks,
            "profile_cpu_submit_block_us": median(submitted), "profile_launch_calls": len(launches),
            "profile_kernel_count": len(kernels), "profile_kernel_sum_us": sum(event["dur"] for event in kernels),
            "profile_max_kernel_gap_us": max(gaps, default=None)}


def profile_timing(bundle, output, *, candidate=None, diagnostic_sides=2, profile_blocks=1):
    import torch

    from .benchmark import measure
    from .source_runtime import load_entry, materialize_cases
    from .source_timing_study import frozen_sources

    if diagnostic_sides < 1 or profile_blocks < 1:
        raise ValueError("profiling requires at least one diagnostic side and trace block")
    origin, paths, specification = frozen_sources(bundle, candidate)
    summary = load_object(bundle / "summary.json")
    settings = summary["inputs"]
    raw = load_object(specification)
    functions = {role: load_entry(path.read_bytes().decode("utf-8"), path, summary["entry"]) for role, path in paths.items()}
    output.mkdir(parents=True, exist_ok=False)
    repeats = settings["block_size"]
    result = {"source_run_id": origin["run_id"], "candidate_id": origin["candidate_id"], "calls_per_block": repeats,
              "wall_blocks": settings["samples"], "diagnostic_sides": diagnostic_sides,
              "profile_blocks": profile_blocks, "warmup_calls": settings["warmup"], "scenarios": {}}
    with execution_lock(Path.home() / ".kernalagent/gpu-benchmark.lock"), torch.no_grad():
        result["runtime"] = sysinfo()
        cases, _ = materialize_cases(settings, raw, include_references=False)
        for case, inputs, _ in cases:
            device = next(arg.device for arg in inputs if isinstance(arg, torch.Tensor) and arg.is_cuda)
            stream = torch.cuda.current_stream(device)
            scene = result["scenarios"][case["name"]] = {}
            for role, fn in functions.items():
                before = gpu_snapshot()
                sides = []
                for _ in range(diagnostic_sides):
                    side = {"event_us_per_call": [], "submit_us_per_block": [], "wall_us_per_block": []}

                    def observe(elapsed_ms, submit_us, wall_us):
                        side["event_us_per_call"].append(elapsed_ms * 1000 / repeats)
                        side["submit_us_per_block"].append(submit_us)
                        side["wall_us_per_block"].append(wall_us)

                    measure(fn, inputs, warmup=settings["warmup"], samples=settings["samples"], block_size=repeats,
                            observe=observe)
                    sides.append(side)
                after = gpu_snapshot()
                name = f"{case['name']}-{role}.json.gz"
                activity = torch.profiler.ProfilerActivity
                with torch.profiler.profile(activities=[activity.CPU, activity.CUDA]) as capture:
                    for _ in range(profile_blocks):
                        with torch.profiler.record_function("kernalagent.block"):
                            with torch.profiler.record_function("kernalagent.submit_block"):
                                for _ in range(repeats - 1):
                                    fn(*inputs)
                                last = fn(*inputs)
                            stream.synchronize()
                            del last
                capture.export_chrome_trace(str(output / name))
                wall = sides[0]["wall_us_per_block"]
                scene[role] = {"trace": name, "untraced_wall_block_us": wall, "wall_median_us_per_call": median(wall) / repeats,
                               "diagnostic_sides": sides, "gpu_before": before, "gpu_after": after,
                               **timing_trace_metrics(output / name)}
    save_result(output / "profile.json", result)
    return result
