import math
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

from .experiment import IMPLEMENTATIONS, SCHEMA_VERSION, TIMING_METHOD, ExperimentConfig, load_object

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


def read_run(path: Path) -> Run:
    result = load_object(path)
    if type(result.get("schema_version")) is not int or result["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"{path}: unsupported result schema_version")
    implementation = result.get("implementation")
    if implementation not in IMPLEMENTATIONS:
        raise ValueError(f"{path}: unknown implementation")
    correctness = result.get("correctness")
    if not isinstance(correctness, dict) or correctness.get("passed") is not True:
        raise ValueError(f"{path}: correctness check did not pass")

    conditions = result.get("conditions")
    if not isinstance(conditions, dict) or CONDITION_FIELDS - conditions.keys():
        raise ValueError(f"{path}: missing experimental conditions")
    if conditions["timing_method"] != TIMING_METHOD:
        raise ValueError(f"{path}: unsupported timing method")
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

    latencies = result.get("latencies_ms")
    if not isinstance(latencies, list) or len(latencies) != sample_count:
        raise ValueError(f"{path}: expected {sample_count} latency samples")
    try:
        valid = all(type(value) in (int, float) and value > 0 and math.isfinite(value) for value in latencies)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"{path}: latency samples must be positive finite numbers")
    return Run(implementation, conditions, latencies)


def comparable_runs(baseline_path: Path, candidate_path: Path) -> tuple[Run, Run]:
    baseline, candidate = read_run(baseline_path), read_run(candidate_path)
    if baseline.conditions != candidate.conditions:
        keys = sorted(baseline.conditions.keys() | candidate.conditions.keys())
        mismatches = [
            f"{key}: {baseline.conditions.get(key)!r} vs {candidate.conditions.get(key)!r}"
            for key in keys
            if key not in baseline.conditions
            or key not in candidate.conditions
            or baseline.conditions[key] != candidate.conditions[key]
        ]
        raise ValueError("experimental conditions differ:\n  " + "\n  ".join(mismatches))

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
