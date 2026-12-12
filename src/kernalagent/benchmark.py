import math
import os
import platform
import subprocess
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import asdict
from functools import cache
from time import perf_counter
from typing import Any

import torch

from .experiment import (
    BLOCK_TIMING_METHOD, SCHEMA_VERSION, TIMING_METHOD, TOLERANCES, ExperimentConfig,
    validate_block_size, validate_implementation,
)
from .operators import REGISTRY


@cache
def driver_version() -> str | None:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return next(iter(result.stdout.split()), None)


def verify(actual: torch.Tensor, expected: torch.Tensor, rtol: float, atol: float) -> dict[str, Any]:
    result = {"passed": False, "max_abs_error": None}
    if actual.shape == expected.shape:
        max_abs_error = (actual.float() - expected.float()).abs().max().item()
        if not math.isfinite(max_abs_error):
            return {**result, "error": "The operator produced a non-finite output or difference"}
        result["max_abs_error"] = max_abs_error

    try:
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    except AssertionError as error:
        return {**result, "error": str(error)}
    return {**result, "passed": True}


def measure(
    operation: Callable[..., Any], inputs: tuple[Any, ...], *, warmup: int, samples: int, block_size: int,
    costs: dict | None = None,
    observe: Callable[[float, float, float], None] | None = None,
    prepare: Callable[[], tuple[Any, ...]] | None = None,
) -> list[float]:
    if prepare is not None and block_size != 1:
        raise ValueError("stateful samples require one call per independently prepared input")
    device = next(arg.device for arg in inputs if isinstance(arg, torch.Tensor) and arg.is_cuda)
    stream = torch.cuda.current_stream(device)
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record(stream)
    stop.record(stream)
    warming = perf_counter()
    for _ in range(warmup):
        operation(*(prepare() if prepare is not None else inputs))
    stream.synchronize()

    if costs is not None:
        costs["warmup_ms"] += (perf_counter() - warming) * 1000
    latencies = []
    repeats = range(block_size - 1)
    trace_range = os.environ.get("KERNALAGENT_NVTX_RANGE")
    with torch.cuda.nvtx.range(trace_range) if trace_range else nullcontext():
        for _ in range(samples):
            arguments = inputs
            if prepare is not None:
                arguments = prepare()
                stream.synchronize()
            entered = perf_counter() if observe else None
            start.record(stream)
            for _ in repeats:
                operation(*arguments)
            output = operation(*arguments)
            stop.record(stream)
            submitted = perf_counter() if observe else None
            stop.synchronize()
            latencies.append(start.elapsed_time(stop))
            if observe:
                observe(latencies[-1], (submitted - entered) * 1e6, (perf_counter() - entered) * 1e6)
            del output
    return latencies


@torch.inference_mode()
def run_benchmark(
    config: ExperimentConfig, implementation: str, recorded_input: dict[str, Any] | None = None,
    *, block_size: int = 1,
) -> dict[str, Any]:
    validate_implementation(config.operator, implementation)
    validate_block_size(block_size)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check the NVIDIA driver and run with `uv run --extra cuda`.")
    if config.dtype == "bfloat16" and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("The current CUDA device does not support native bfloat16.")

    device = torch.device("cuda", torch.cuda.current_device())
    gpu = torch.cuda.get_device_properties(device)
    generator = torch.Generator(device="cpu").manual_seed(config.seed)
    operator = REGISTRY[config.operator]
    dtype = getattr(torch, config.dtype)
    rtol, atol = TOLERANCES[config.dtype]
    atol = operator.absolute_tolerances.get(config.dtype, atol)
    source = {"torch_builtin": operator.source, "torch_eager": "KernalAgent PyTorch eager"}.get(
        implementation, "KernalAgent NVRTC CUDA C++"
    )
    runtime = {"pytorch": torch.__version__, "cuda": torch.version.cuda,
               "python": platform.python_version(), "os": platform.platform()}
    verification_reference = "torch_builtin"
    if recorded_input is None:
        inputs = tuple(
            torch.randn(shape, generator=generator, dtype=torch.float32, device="cpu").to(device=device, dtype=dtype)
            for shape in operator.input_shapes(config.shape)
        )
        input_conditions = {"input_generation": "torch_cpu_randn_float32_then_cast_v1"}
    elif config.operator == "attention":
        from .sdpa import ATOL, RTOL, benchmark_attention

        samples, correctness, details = benchmark_attention(config, recorded_input, implementation, block_size)
        input_conditions = {"input_generation": "captured_sdpa_v1", "input_sha256": recorded_input["sha256"],
                            "workload": recorded_input["workload"], "sdpa": recorded_input["sdpa"],
                            "tensor_layout": {name: {key: entry[key] for key in ("shape", "stride", "dtype")}
                                              for name, entry in recorded_input["tensors"].items()}}
        rtol, atol = RTOL, ATOL
        source, verification_reference = operator.source, "sdpa_math"
        runtime["cudnn"] = torch.backends.cudnn.version()
    else:
        tensor = torch.tensor(recorded_input["values"], dtype=torch.float32).reshape(config.shape)
        if not torch.isfinite(tensor).all().item():
            raise ValueError("recorded input values must be finite")
        inputs = (tensor.to(device=device, dtype=dtype),)
        input_conditions = {
            "input_generation": "recorded_tensor_v1",
            "input_sha256": recorded_input["sha256"],
            "workload": recorded_input["workload"],
        }

    if config.operator != "attention":
        samples, correctness, details = time_operator(operator, implementation, inputs, config, block_size, rtol, atol)
    config_fields = asdict(config)
    del config_fields["operator"]

    return {
        "schema_version": SCHEMA_VERSION, "quality_version": 1,
        "implementation": implementation,
        "source": source,
        "implementation_details": details,
        "conditions": {
            "operator": config.operator,
            **operator.parameters,
            "config": config_fields,
            **input_conditions,
            "accumulation_dtype": "backend_dependent" if config.operator == "attention" else "float32",
            "timing_method": TIMING_METHOD if block_size == 1 else BLOCK_TIMING_METHOD,
            **({"calls_per_sample": block_size} if block_size > 1 else {}),
            "device": {
                "name": gpu.name,
                "compute_capability": [gpu.major, gpu.minor],
                "total_memory_bytes": gpu.total_memory,
                "driver_version": driver_version(),
            },
            "runtime": runtime,
            "verification": {"reference": verification_reference, "rtol": rtol, "atol": atol},
        },
        "correctness": correctness,
        "latencies_ms": [sample / block_size for sample in samples],
        **({"block_elapsed_ms": samples} if block_size > 1 else {}),
        **({"trace_range": trace_range} if (trace_range := os.environ.get("KERNALAGENT_NVTX_RANGE")) else {}),
    }


def time_operator(operator, implementation, inputs, config, block_size, rtol, atol):
    reference, candidate = operator.implementations(torch)
    known = {"torch_builtin": reference, "torch_eager": candidate}
    prepared = (nullcontext((known[implementation], {})) if implementation in known
                else operator.optimized[implementation](torch, inputs))
    with prepared as (operation, details):
        # Run the reference first so its startup does not enter candidate initialization time.
        expected = reference(*inputs)
        stream = torch.cuda.current_stream(inputs[0].device)
        stream.synchronize()
        first_call = perf_counter()
        actual = operation(*inputs)
        stream.synchronize()
        first_call_ms = (perf_counter() - first_call) * 1000
        correctness = verify(actual, expected, rtol, atol)
        del actual, expected
        samples = measure(operation, inputs, warmup=config.warmup, samples=config.samples, block_size=block_size) if correctness["passed"] else []
    return samples, correctness, {**details, "first_call_ms": first_call_ms}
