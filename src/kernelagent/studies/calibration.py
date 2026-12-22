import gzip
import json
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter, time
from kernelagent.agent.search import SLOWER
from kernelagent.analysis.activity import capture_trace, export_trace
from kernelagent.analysis.execution import execution_comparison, private_scenarios, validate_execution
from kernelagent.benchmarking.experiment import load_object, save_result
from kernelagent.benchmarking.pair import execution_lock
from kernelagent.evidence.verify import open_source_evidence
from kernelagent.runtime.trials import FASTER, sysinfo


def trace_bundle(bundle, candidate):
    import torch

    from kernelagent.evidence.verify import frozen_sources

    origin, paths, specification = frozen_sources(bundle, candidate)
    summary = load_object(bundle / "summary.json")
    holdouts = private_scenarios(load_object(bundle / "plan.json")["result"])
    with execution_lock(Path.home() / ".kernelagent/gpu-benchmark.lock"), torch.no_grad():
        result = execution_comparison(paths, origin["entry"], summary["inputs"], load_object(specification), holdouts)
        visible = {row["name"]: row["input_sha256"] for row in load_object(bundle / "profile.json")["result"]
                   if row["name"] not in holdouts}
        validate_execution(result, origin["entry"], visible, paths["baseline"].read_bytes().decode(),
                           paths["candidate"].read_bytes().decode())
        result.update(origin=origin, runtime=sysinfo())
    return result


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
        with open_source_evidence(directory) as (bundle, proof):
            summary = load_object(bundle / "summary.json")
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
    fields = "name,pstate,temperature.gpu,clocks.sm,clocks.mem,power.draw,power.limit,utilization.gpu,memory.used,driver_version"
    started = perf_counter()
    result = {"timestamp_s": time()}
    try:
        row = subprocess.check_output(["nvidia-smi", "-i", "0", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                                      text=True, timeout=5, stderr=subprocess.PIPE).strip()
        result.update({key: None if "N/A" in value or "Not Supported" in value else value.strip()
                       for key, value in zip(fields.split(","), row.split(","), strict=True)})
    except (OSError, subprocess.SubprocessError) as error:
        result["unavailable"] = str(error)
    result["query_ms"] = (perf_counter() - started) * 1000
    return result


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
    submitted = [event["dur"] for event in annotations if event["name"] == "kernelagent.submit_block"]
    trace_blocks = []
    for block in (event for event in annotations if event["name"] == "kernelagent.block"):
        observed = [event for event in kernels if block["ts"] <= event["ts"] < block["ts"] + block["dur"]]
        trace_blocks.append({"kernel_count": len(observed) or None,
                             "kernel_sum_us": sum(event["dur"] for event in observed) if observed else None,
                             "kernel_span_us": (max(event["ts"] + event["dur"] for event in observed) -
                                                min(event["ts"] for event in observed)) if observed else None})
    return {"scope": "Temporal observations inside synchronized host blocks, not attribution to CPU launches.",
            "profile_submit_us_by_block": submitted, "profile_gpu_by_block": trace_blocks,
            "profile_cpu_submit_block_us": median(submitted) if submitted else None, "profile_launch_calls": len(launches),
            "profile_kernel_count": len(kernels) or None, "profile_kernel_sum_us": sum(event["dur"] for event in kernels) if kernels else None,
            "profile_max_kernel_gap_us": max(gaps, default=None)}


def profile_timing(bundle, output, *, candidate=None, diagnostic_sides=2, profile_blocks=1):
    import torch

    from kernelagent.benchmarking.timing import measure
    from kernelagent.runtime.inputs import load_entry, materialize_cases
    from kernelagent.evidence.verify import frozen_sources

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
    with execution_lock(Path.home() / ".kernelagent/gpu-benchmark.lock"), torch.no_grad():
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
                with capture_trace() as (capture, failure):
                    for _ in range(profile_blocks):
                        with torch.profiler.record_function("kernelagent.block"):
                            with torch.profiler.record_function("kernelagent.submit_block"):
                                for _ in range(repeats - 1):
                                    fn(*inputs)
                                last = fn(*inputs)
                            stream.synchronize()
                            del last
                # PyTorch's .gz exporter internally creates another narrow-path temporary file.
                (output / name).write_bytes(gzip.compress(export_trace(capture)))
                wall = sides[0]["wall_us_per_block"]
                scene[role] = {"trace": name, "limitation": failure, "untraced_wall_block_us": wall, "wall_median_us_per_call": median(wall) / repeats,
                               "diagnostic_sides": sides, "gpu_before": before, "gpu_after": after,
                               **timing_trace_metrics(output / name)}
    save_result(output / "profile.json", result)
    return result
