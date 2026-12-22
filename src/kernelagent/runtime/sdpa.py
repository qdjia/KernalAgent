"""SDPA probing, correctness checking and timing on the captured call layout."""

from contextlib import nullcontext
from time import perf_counter
from warnings import catch_warnings, simplefilter

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.profiler import ProfilerActivity, profile

from kernelagent.capture.attention_input import BACKENDS, DEFAULT, restore_inputs, unpack_tensor

OPERATORS = {
    "aten::_scaled_dot_product_flash_attention": "sdpa_flash",
    "aten::_scaled_dot_product_efficient_attention": "sdpa_efficient",
    "aten::_scaled_dot_product_cudnn_attention": "sdpa_cudnn",
    "aten::_scaled_dot_product_attention_math": "sdpa_math",
}
RTOL, ATOL = 0.01, 0.002


def operation(flags):
    def call(q, k, v, mask=None):
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0, **flags)

    return call


def backend_context(name):
    return nullcontext() if name == DEFAULT else sdpa_kernel(getattr(SDPBackend, BACKENDS[name]))


def observed_call(call, inputs):
    with profile(activities=[ProfilerActivity.CPU]) as trace:
        result = call(*inputs)
    events = {event.key for event in trace.key_averages()}
    detected = {key: backend for key, backend in OPERATORS.items() if key in events}
    return result, {"actual_backend": next(iter(detected.values())) if len(detected) == 1 else "unknown",
                    "aten_dispatch_ops": sorted(detected), "evidence": "PyTorch CPU profiler ATen dispatch"}


def clean_message(error):
    return str(error).split(" (Triggered internally at", 1)[0]


def expected_outputs(call, inputs, recorded):
    from kernelagent.benchmarking.timing import verify

    captured = unpack_tensor(recorded["tensors"]["output"], inputs[0].device)
    with backend_context("sdpa_math"):
        expected = call(*inputs)
    math_check = verify(expected, captured, RTOL, ATOL)
    if not math_check["passed"]:
        raise RuntimeError(f"mathematical SDPA differs from the captured output: {math_check}")
    return expected, captured


@torch.inference_mode()
def probe_attention(recorded):
    from kernelagent.benchmarking.timing import driver_version, verify

    inputs = restore_inputs(recorded, "cuda")
    flags = recorded["sdpa"]
    call = operation(flags)
    expected, captured = expected_outputs(call, inputs, recorded)
    q, k, v, *mask = inputs
    cuda = torch.backends.cuda
    params = cuda.SDPAParams(q, k, v, mask[0] if mask else None, 0.0, flags["is_causal"], flags["enable_gqa"])
    checks = {"sdpa_flash": cuda.can_use_flash_attention, "sdpa_efficient": cuda.can_use_efficient_attention,
              "sdpa_cudnn": cuda.can_use_cudnn_attention}
    rows = {}
    for name in (DEFAULT, *BACKENDS):
        with catch_warnings(record=True) as warnings:
            simplefilter("always")
            capable = checks[name](params, debug=True) if name in checks else True
            try:
                with backend_context(name):
                    actual, dispatch = observed_call(call, inputs)
                torch.cuda.synchronize()
                math = verify(actual, expected, RTOL, ATOL)
                replay = verify(actual, captured, RTOL, ATOL)
                verified_backend = dispatch["actual_backend"] != "unknown" and (name == DEFAULT or name == dispatch["actual_backend"])
                available = verified_backend and math["passed"] and replay["passed"]
                row = {**dispatch, "supported": available, "math_check": math, "capture_check": replay}
                if not available:
                    row["reason"] = "dispatch identity or output validation failed"
            except RuntimeError as error:
                row = {"supported": False, "reason": clean_message(error)}
            rows[name] = {**row, "capability_api": capable,
                          "warnings": list(dict.fromkeys(clean_message(item.message) for item in warnings
                                                         if "Profiler clears events" not in str(item.message)))}
    return {"device": torch.cuda.get_device_name(), "driver": driver_version(), "pytorch": torch.__version__,
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "input_sha256": recorded["sha256"],
            "backends": rows}


def benchmark_attention(config, recorded, implementation, block_size):
    from kernelagent.benchmarking.timing import measure, verify

    if not recorded:
        raise ValueError("attention benchmarks require recorded Q/K/V inputs")
    stream = torch.cuda.current_stream()
    stream.synchronize()
    started = perf_counter()
    inputs = restore_inputs(recorded, "cuda")
    stream.synchronize()
    setup_ms = (perf_counter() - started) * 1000
    call = operation(recorded["sdpa"])
    expected, captured = expected_outputs(call, inputs, recorded)
    with backend_context(implementation):
        started = perf_counter()
        actual = call(*inputs)
        stream.synchronize()
        first_call_ms = (perf_counter() - started) * 1000
        correctness = verify(actual, expected, RTOL, ATOL)
        capture_check = verify(actual, captured, RTOL, ATOL)
        correctness = {**correctness, "capture_check": capture_check,
                       "passed": correctness["passed"] and capture_check["passed"]}
        del actual, expected, captured
        traced_output, dispatch = observed_call(call, inputs)
        stream.synchronize()
        del traced_output
        selected = dispatch["actual_backend"]
        if selected == "unknown" or (implementation != DEFAULT and selected != implementation):
            raise RuntimeError(f"{implementation} dispatched to {selected}; benchmark cannot establish backend identity")
        torch.cuda.reset_peak_memory_stats()
        start_memory = torch.cuda.memory_allocated()
        samples = measure(call, inputs, warmup=config.warmup, samples=config.samples, block_size=block_size) if correctness["passed"] else []
        peak = torch.cuda.max_memory_allocated()
    return samples, correctness, {
        **dispatch, "requested_backend": implementation, "first_call_ms": first_call_ms,
        "input_layout_setup_ms": setup_ms, "input_layout_in_timing": False,
        "allocated_before_timing_bytes": start_memory, "peak_allocated_bytes": peak,
        "peak_increment_bytes": peak - start_memory,
    }
