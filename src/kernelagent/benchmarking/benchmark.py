import platform
import torch
from contextlib import nullcontext
from dataclasses import asdict
from time import perf_counter
from typing import Any
from kernelagent import project_env
from kernelagent.benchmarking.experiment import (BLOCK_TIMING_METHOD, ExperimentConfig, SCHEMA_VERSION,
                                                 TIMING_METHOD, TOLERANCES, validate_block_size,
                                                 validate_implementation)
from kernelagent.benchmarking.timing import driver_version, measure, verify
from kernelagent.runtime.operators import REGISTRY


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
    source = {"torch_builtin": operator.source, "torch_eager": "KernelAgent PyTorch eager"}.get(
        implementation, "KernelAgent NVRTC CUDA C++"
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
        from kernelagent.runtime.sdpa import ATOL, RTOL, benchmark_attention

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
        **({"trace_range": trace_range} if (trace_range := project_env("NVTX_RANGE")) else {}),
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
