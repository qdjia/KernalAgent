import math
import subprocess
import torch
from collections.abc import Callable
from contextlib import nullcontext
from functools import cache
from time import perf_counter
from typing import Any
from kernelagent import project_env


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
    trace_range = project_env("NVTX_RANGE")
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
