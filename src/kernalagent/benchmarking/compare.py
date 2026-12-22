import math
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

from kernalagent.capture.attention_input import BACKENDS, DEFAULT
from kernalagent.benchmarking.experiment import BLOCK_TIMING_METHOD, SCHEMA_VERSION, TIMING_METHOD, ExperimentConfig, load_object, validate_implementation

CONDITION_FIELDS = {
    "operator",
    "axis",
    "config",
    "input_generation",
    "accumulation_dtype",
    "timing_method",
    "device",
    "runtime",
    "verification",
}


@dataclass(frozen=True)
class Run:
    implementation: str
    conditions: dict[str, Any]
    latencies_ms: list[float]


def read_run(path: Path, *, result: dict[str, Any] | None = None) -> Run:
    if result is None:
        result = load_object(path)
    if type(result.get("schema_version")) is not int or result["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"{path}: unsupported result schema_version")
    implementation = result.get("implementation")
    correctness = result.get("correctness")
    if not isinstance(correctness, dict) or correctness.get("passed") is not True:
        raise ValueError(f"{path}: correctness check did not pass")

    conditions = result.get("conditions")
    if not isinstance(conditions, dict) or CONDITION_FIELDS - conditions.keys():
        raise ValueError(f"{path}: missing experimental conditions")
    timing = conditions["timing_method"]
    if timing not in (TIMING_METHOD, BLOCK_TIMING_METHOD):
        raise ValueError(f"{path}: unsupported timing method")
    block_size = conditions.get("calls_per_sample", 1)
    if type(block_size) is not int or (block_size < 2 if timing == BLOCK_TIMING_METHOD else block_size != 1):
        raise ValueError(f"{path}: calls_per_sample does not match the timing method")
    for field, required in (
        ("device", {"name", "compute_capability", "total_memory_bytes", "driver_version"}),
        ("runtime", {"pytorch", "cuda", "python", "os"}),
        ("verification", {"reference", "rtol", "atol"}),
    ):
        values = conditions[field]
        if not isinstance(values, dict) or required - values.keys():
            raise ValueError(f"{path}: incomplete conditions.{field}")

    config = conditions["config"]
    if not isinstance(config, dict):
        raise ValueError(f"{path}: conditions.config must be an object")
    try:
        sample_count = ExperimentConfig.parse(config, conditions["operator"]).samples
    except ValueError as error:
        raise ValueError(f"{path}: invalid conditions.config: {error}") from error
    validate_implementation(conditions["operator"], implementation)
    if conditions["operator"] == "attention":
        details = result.get("implementation_details", {})
        backend = details.get("actual_backend") if isinstance(details, dict) else None
        capture = correctness.get("capture_check")
        if (backend not in BACKENDS or details.get("requested_backend") != implementation or
            not details.get("aten_dispatch_ops") or (implementation != DEFAULT and backend != implementation) or
            conditions["verification"]["reference"] != "sdpa_math" or
            not isinstance(capture, dict) or capture.get("passed") is not True):
            raise ValueError(f"{path}: SDPA backend dispatch or captured output is unverified")

    latencies = result.get("latencies_ms")
    if not isinstance(latencies, list) or len(latencies) != sample_count:
        raise ValueError(f"{path}: expected {sample_count} latency samples")
    try:
        valid = all(type(value) in (int, float) and value > 0 and math.isfinite(value) for value in latencies)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"{path}: latency samples must be positive finite numbers")
    if timing == BLOCK_TIMING_METHOD:
        elapsed = result.get("block_elapsed_ms")
        try:
            valid = isinstance(elapsed, list) and len(elapsed) == sample_count and all(
                type(total) in (int, float) and total / block_size == per_call
                for total, per_call in zip(elapsed, latencies)
            )
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError(f"{path}: block_elapsed_ms does not match the per-call latency samples")
    return Run(implementation, conditions, latencies)


def check_conditions(baseline: dict, candidate: dict) -> None:
    if baseline != candidate:
        keys = sorted(baseline.keys() | candidate.keys())
        mismatches = [
            f"{key}: {baseline.get(key)!r} vs {candidate.get(key)!r}"
            for key in keys
            if key not in baseline or key not in candidate or baseline[key] != candidate[key]
        ]
        raise ValueError("experimental conditions differ:\n  " + "\n  ".join(mismatches))


def comparable_runs(baseline_path: Path, candidate_path: Path) -> tuple[Run, Run]:
    baseline, candidate = read_run(baseline_path), read_run(candidate_path)
    check_conditions(baseline.conditions, candidate.conditions)
    return baseline, candidate


def compare(baseline_path: Path, candidate_path: Path) -> str:
    baseline, candidate = comparable_runs(baseline_path, candidate_path)
    baseline_median = median(baseline.latencies_ms)
    candidate_median = median(candidate.latencies_ms)
    return "\n".join(
        [
            f"Baseline  {baseline.implementation}: {baseline_median:.6f} ms median ({len(baseline.latencies_ms)} samples)",
            f"Candidate {candidate.implementation}: {candidate_median:.6f} ms median ({len(candidate.latencies_ms)} samples)",
            f"Candidate speedup (baseline / candidate): {baseline_median / candidate_median:.4f}x",
        ]
    )
