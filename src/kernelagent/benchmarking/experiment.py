import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from kernelagent.runtime.operators import REGISTRY
from kernelagent.capture.attention_input import validate_input

BUILTIN_IMPLEMENTATIONS = ("torch_builtin", "torch_eager")
IMPLEMENTATIONS = (*BUILTIN_IMPLEMENTATIONS, *dict.fromkeys(
    name for operator in REGISTRY.values() for name in (*operator.optimized, *operator.builtin_ids)
    if name not in BUILTIN_IMPLEMENTATIONS
))
TOLERANCES = {
    "float32": (1e-5, 1e-7),
    "float16": (1e-3, 1e-7),
    "bfloat16": (8e-3, 1e-7),
}
SCHEMA_VERSION = 1
TIMING_METHOD = "cuda_events_single_call_ms"
BLOCK_TIMING_METHOD = "cuda_events_block_mean_ms"


def validate_implementation(operator: str, implementation: str) -> None:
    supported = (*REGISTRY[operator].builtin_ids, *REGISTRY[operator].optimized)
    if implementation not in supported:
        raise ValueError(f"unsupported implementation {implementation!r} for {operator}; choose {', '.join(supported)}")


def validate_block_size(block_size: int) -> None:
    if type(block_size) is not int or block_size < 1:
        raise ValueError("block_size must be a positive integer")


@dataclass(frozen=True)
class ExperimentConfig:
    shape: tuple[int, ...]
    dtype: str
    warmup: int
    samples: int
    seed: int
    operator: str = "softmax"

    @classmethod
    def parse(cls, config: dict[str, Any], operator: str = "softmax") -> "ExperimentConfig":
        if not isinstance(operator, str) or operator not in REGISTRY:
            raise ValueError(f"operator must be one of: {', '.join(REGISTRY)}")
        keys = {"shape", "dtype", "warmup", "samples", "seed"}
        if config.keys() != keys:
            raise ValueError(f"config must contain exactly these fields: {', '.join(sorted(keys))}")

        shape = config["shape"]
        if (
            not isinstance(shape, list)
            or not shape
            or any(type(size) is not int or size < 1 for size in shape)
        ):
            raise ValueError("shape must be a nonempty array of positive integers")
        REGISTRY[operator].input_shapes(tuple(shape))

        dtype = config["dtype"]
        if not isinstance(dtype, str) or dtype not in TOLERANCES:
            raise ValueError(f"dtype must be one of: {', '.join(TOLERANCES)}")

        warmup, samples, seed = config["warmup"], config["samples"], config["seed"]
        if type(warmup) is not int or warmup < 0:
            raise ValueError("warmup must be a nonnegative integer")
        if type(samples) is not int or samples < 1:
            raise ValueError("samples must be a positive integer")
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError("seed must be an unsigned 64-bit integer")
        return cls(tuple(shape), dtype, warmup, samples, seed, operator)


def load_case(path: Path, *, config_sha256: str | None = None) -> tuple[ExperimentConfig, dict[str, Any] | None]:
    payload = load_object(path, expected_sha256=config_sha256)
    input_file = payload.pop("input_file", None)
    config = ExperimentConfig.parse(payload, payload.pop("operator", "softmax"))
    if input_file is None:
        if config.operator == "attention":
            raise ValueError("attention requires a recorded input_file with Q/K/V")
        return config, None
    if config.operator not in {"softmax", "attention"} or not isinstance(input_file, str) or not input_file:
        raise ValueError("input_file requires softmax or attention and a nonempty JSON path")

    source = path.parent / input_file
    data = source.read_bytes()
    recorded = json.loads(data)
    if config.operator == "attention":
        validate_input(recorded, config.shape, config.dtype)
        return config, {**recorded, "sha256": hashlib.sha256(data).hexdigest(), "source_path": source}
    if not isinstance(recorded, dict) or recorded.get("shape") != list(config.shape):
        raise ValueError(f"{source}: recorded input shape differs from experiment shape")
    values, workload = recorded.get("values"), recorded.get("workload")
    if not isinstance(values, list) or len(values) != math.prod(config.shape):
        raise ValueError(f"{source}: expected one value per element of the recorded shape")
    try:
        finite = all(type(value) in (int, float) and math.isfinite(value) for value in values)
    except OverflowError:
        finite = False
    if not finite or not isinstance(workload, dict) or not isinstance(workload.get("model"), str):
        raise ValueError(f"{source}: recorded input requires finite values and workload model metadata")
    return config, {**recorded, "sha256": hashlib.sha256(data).hexdigest(), "source_path": source}


def load_object(path: Path, *, expected_sha256: str | None = None) -> dict[str, Any]:
    try:
        data = path.read_bytes()
        if expected_sha256 is not None and hashlib.sha256(data).hexdigest() != expected_sha256:
            raise ValueError("config_sha256 differs from the saved plan or pair spec")
        payload = json.loads(data.decode("utf-8-sig"))
    except (ValueError, OSError) as error:
        raise ValueError(f"{path}: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return payload


def save_result(path: Path, result: dict[str, Any]) -> None:
    save_text(path, json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def save_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        temporary_path.write_text(content, encoding="utf-8", newline="\n")
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)
