"""Input generation, source-line profiling and full-entry CUDA timing."""

import hashlib
import math
import re
import sys
from ctypes import string_at

from .source_replay import capture_metadata, captured_digests, restore_arguments, restore_capture
from .source_rules import parse_entry

DTYPES = {"float16", "bfloat16", "float32", "bool"}


def validate_inputs(raw, source, entry):
    _, function = parse_entry(source, entry)
    count = len(function.args.posonlyargs) + len(function.args.args)
    settings = {"warmup": 20, "samples": 35, "block_size": 4, "rounds": 3, "rtol": 0.001, "atol": 0.0001}
    if not isinstance(raw, dict) or set(raw) - (settings.keys() | {"scenarios"}):
        raise ValueError("invalid input specification fields")
    settings.update(raw)
    for key, low, high in (("warmup", 1, 200), ("samples", 5, 200), ("block_size", 1, 64), ("rounds", 2, 8)):
        if type(settings[key]) is not int or not low <= settings[key] <= high:
            raise ValueError(f"{key} must be between {low} and {high}")
    for key in ("rtol", "atol"):
        if type(settings[key]) not in (int, float) or not math.isfinite(settings[key]) or not 0 <= settings[key] <= 0.05:
            raise ValueError(f"invalid {key}; expected a finite tolerance between 0 and 0.05")
    cases = settings.get("scenarios")
    if not isinstance(cases, list) or not 1 <= len(cases) <= 8:
        raise ValueError("scenarios must contain 1–8 input cases")
    names = set()
    normalized = []
    source_hash = hashlib.sha256(source.encode("utf-8")).hexdigest()
    for case in cases:
        if not isinstance(case, dict) or set(case) not in ({"name", "seed", "args"}, {"name", "capture"}):
            raise ValueError("each scenario requires a name and either seed/args or a capture")
        label = case["name"]
        if not isinstance(label, str) or not re.fullmatch(r"[a-z0-9_-]{1,24}", label) or label in names:
            raise ValueError("scenario names must be unique lowercase identifiers")
        names.add(label)
        if "capture" in case:
            normalized.append({"name": label, **capture_metadata(case["capture"], count, source_hash)})
            continue
        seed, args = case["seed"], case["args"]
        if type(seed) is not int or not 0 <= seed < 2**63 or not isinstance(args, list) or len(args) != count:
            raise ValueError(f"{label}: invalid seed or positional argument count (expected {count})")
        total = 0
        for spec in args:
            if not isinstance(spec, dict) or set(spec) != {"shape", "dtype", "device"}:
                raise ValueError(f"{label}: each argument requires shape, dtype and device")
            shape, dtype = spec["shape"], spec["dtype"]
            if spec["device"] != "cuda" or not isinstance(dtype, str) or dtype not in DTYPES:
                raise ValueError(f"{label}: use CUDA and a supported dtype: {', '.join(sorted(DTYPES))}")
            if not isinstance(shape, list) or not 1 <= len(shape) <= 5 or any(type(n) is not int or n < 1 for n in shape):
                raise ValueError(f"{label}: shape requires 1–5 positive integer dimensions")
            total += 4 * math.prod(shape)
        if total > 128 * 1024 * 1024:
            raise ValueError(f"{label}: generated inputs exceed 128 MiB")
        normalized.append(case)
    settings["scenarios"] = normalized
    return settings


def materialize_cases(settings, raw, *, include_references=True):
    cases, references = [], {}
    for case, original in zip(settings["scenarios"], raw["scenarios"], strict=True):
        if "capture" in case:
            if include_references:
                args, references[case["name"]] = restore_capture(original["capture"])
            else:
                args = restore_arguments(original["capture"])
            cases.append((case, args, captured_digests(case)))
        else:
            cases.append((case, *inputs_for(case)))
    return cases, references


def inputs_for(case):
    import torch

    generator = torch.Generator(device="cpu").manual_seed(case["seed"])
    values, digests = [], []
    for spec in case["args"]:
        raw = torch.randn(spec["shape"], dtype=torch.float32, generator=generator)
        cpu = raw.gt(0) if spec["dtype"] == "bool" else raw.to(getattr(torch, spec["dtype"]))
        digests.append(hashlib.sha256(string_at(cpu.data_ptr(), cpu.numel() * cpu.element_size())).hexdigest())
        values.append(cpu.to("cuda"))
    return tuple(values), digests


def load_entry(source, filename, entry):
    namespace = {"__name__": "kernalagent_user_source", "__file__": str(filename)}
    exec(compile(source, str(filename), "exec"), namespace)
    return namespace[entry]


def _tensor_output(value, input_pointers):
    import torch

    if isinstance(value, torch.Tensor):
        if value.layout != torch.strided:
            raise ValueError("output tensor must have strided layout")
        if (value.is_floating_point() or value.is_complex()) and not torch.isfinite(value).all().item():
            raise ValueError("output tensor contains non-finite values")
        pointer = value.untyped_storage().data_ptr()
        return ("tensor", value.clone(), str(value.device), input_pointers.get(pointer), value.stride())
    if type(value) in (list, tuple):
        return (type(value).__name__, [_tensor_output(item, input_pointers) for item in value])
    if type(value) is dict and all(type(key) is str for key in value):
        return ("dict", {key: _tensor_output(item, input_pointers) for key, item in value.items()})
    if value is None or type(value) in (str, bool, int, float):
        if type(value) is float and not math.isfinite(value):
            raise ValueError("scalar output is non-finite")
        return (type(value).__name__, value)
    raise ValueError(f"unsupported output structure: {type(value).__name__}")


def checked_call(function, inputs):
    import torch

    tensors = [(index, arg) for index, arg in enumerate(inputs) if isinstance(arg, torch.Tensor)]
    copies = [tensor.clone() for _, tensor in tensors]
    input_meta = [(tensor.shape, tensor.stride(), tensor.data_ptr(), tensor._version) for _, tensor in tensors]
    devices = {tensor.device for _, tensor in tensors if tensor.is_cuda}
    cpu_rng = torch.get_rng_state()
    gpu_rng = {device: torch.cuda.get_rng_state(device) for device in devices}
    output = function(*inputs)
    for (_, tensor), previous, meta in zip(tensors, copies, input_meta):
        if (tensor.shape, tensor.stride(), tensor.data_ptr(), tensor._version) != meta or not torch.equal(tensor, previous):
            raise ValueError("entry mutated an input tensor")
    if not torch.equal(cpu_rng, torch.get_rng_state()) or any(not torch.equal(state, torch.cuda.get_rng_state(device))
                                                            for device, state in gpu_rng.items()):
        raise ValueError("entry consumed random state")
    pointers = {tensor.untyped_storage().data_ptr(): index for index, tensor in tensors}
    return _tensor_output(output, pointers)


def check_reference(actual, reference, settings):
    return compare_result(_tensor_output(reference, {}), actual, settings)


def compare_result(expected, actual, settings):
    rtol, atol = settings["rtol"], settings["atol"]
    errors = [] if expected[0] == "tuple" and all(item[0] == "tensor" for item in expected[1]) else None
    maximum = compare_outputs(expected, actual, rtol, atol, errors=errors)
    result = {"passed": True, "max_abs_error": maximum, "rtol": rtol, "atol": atol}
    if errors is not None:
        result["output_max_abs_errors"] = errors
    return result


def compare_outputs(origin, candidate, rtol, atol, *, errors=None):
    import torch

    kind, left, *metadata = origin
    other, right, *candidate_meta = candidate
    if kind != other:
        raise ValueError(f"output structure changed: expected {kind}, got {other}")
    if metadata != candidate_meta:
        raise ValueError(f"output metadata (device, input alias, stride) changed: expected {tuple(metadata)}, got {tuple(candidate_meta)}")
    if kind == "tensor":
        torch.testing.assert_close(left, right, rtol=rtol, atol=atol)
        error = 0.0
        if left.numel() and (left.is_floating_point() or left.is_complex()):
            common_dtype = torch.complex128 if left.is_complex() else torch.float64
            error = (left.to(common_dtype) - right.to(common_dtype)).abs().max().item()
        if errors is not None:
            errors.append(error)
        return error
    if kind in ("tuple", "list", "dict"):
        if len(left) != len(right) or (kind == "dict" and left.keys() != right.keys()):
            raise ValueError("output container keys or length changed")
        pairs = ((left[key], right[key]) for key in left) if kind == "dict" else zip(left, right)
        return max((compare_outputs(a, b, rtol, atol, errors=errors) for a, b in pairs), default=0.0)
    if left != right:
        raise ValueError("non-tensor output changed")
    return 0.0


def guard(rewrite, parameters, cases):
    if not all(argument in parameters for argument in rewrite.arguments):
        return "rewrite operands must be direct input tensors"
    for case in cases:
        specs = [case["args"][parameters.index(argument)] for argument in rewrite.arguments]
        if rewrite.rule == "llama_gqa":
            if any(spec.get("dtype") != "float16" or len(spec["shape"]) != 4 for spec in specs[:4]):
                return f"{case['name']}: grouped eager attention requires rank-4 FP16 Q/K/V and an additive mask"
            q, k, v, mask = (spec["shape"] for spec in specs[:4])
            scale, dropout, groups, training = (spec.get("scalar") for spec in specs[4:])
            if (type(groups) is not int or groups <= 1 or q[1] != groups * k[1] or k != v or q[0] != k[0] or q[-1] != k[-1] or
                    mask[0] not in (1, q[0]) or mask[1] not in (1, q[1]) or mask[2] not in (1, q[-2]) or mask[3] < k[-2] or
                    type(scale) not in (int, float) or scale <= 0 or dropout != 0.0 or training is not False):
                return f"{case['name']}: incompatible GQA groups, additive mask, scaling or inference dropout"
            continue
        if rewrite.rule == "rms_norm":
            hidden, weight, eps = specs
            value = eps.get("scalar")
            if (hidden.get("dtype") not in ("float16", "bfloat16", "float32") or weight.get("dtype") != hidden["dtype"] or
                    weight["shape"] != hidden["shape"][-1:] or type(value) not in (int, float) or not math.isfinite(value) or value <= 0):
                return f"{case['name']}: RMSNorm requires floating-point input and matching 1-D weight with a captured positive epsilon"
            continue
        if any(spec.get("dtype") not in ("float16", "bfloat16", "float32") for spec in specs):
            return f"{case['name']}: fused operation requires floating-point operands"
        if rewrite.rule == "sdpa":
            q, k, v = [spec["shape"] for spec in specs]
            if (not all(len(shape) == 4 for shape in (q, k, v)) or q[:2] != k[:2] or k != v or q[-1] != k[-1]
                or len({spec["dtype"] for spec in specs}) != 1):
                return f"{case['name']}: SDPA requires matching B/H/head dimensions and dtype, without GQA broadcasting"
    return None


def profile_entry(function, filename, inputs, *, repeats=3, execution=False):
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_leaves

    labels, intervals, dispatches = {}, [], []

    class Capture(TorchDispatchMode):
        def __init__(self, profiler_active):
            self.profiler_active = profiler_active

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            frame = sys._getframe(1)
            line = None
            while frame:
                if frame.f_code.co_filename == str(filename):
                    line = frame.f_lineno
                    break
                frame = frame.f_back
            operator = str(func)
            shapes = tuple(tuple(arg.shape) for arg in args if isinstance(arg, torch.Tensor))
            key = (line, operator, shapes)
            label = labels.setdefault(key, f"source-op-{len(labels) + 1}")
            if self.profiler_active:
                with torch.profiler.record_function(label):
                    output = func(*args, **(kwargs or {}))
                if execution:
                    storage = {arg.untyped_storage().data_ptr() for arg in tree_leaves((args, kwargs))
                               if isinstance(arg, torch.Tensor)}
                    dispatches.append({"line": line, "operator": operator,
                                       "distinct_outputs": [{"shape": list(arg.shape), "dtype": str(arg.dtype)}
                                                            for arg in tree_leaves(output) if isinstance(arg, torch.Tensor)
                                                            and arg.untyped_storage().data_ptr() not in storage]})
                return output
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            output = func(*args, **(kwargs or {}))
            stop.record()
            intervals.append((label, start, stop))
            return output

    def execute(profile):
        with Capture(profile):
            for _ in range(repeats):
                function(*inputs)
        torch.cuda.synchronize()

    activities = torch.profiler.ProfilerActivity
    limitation = None
    try:
        with torch.profiler.profile(activities=[activities.CPU, activities.CUDA], record_shapes=True) as trace:
            execute(True)
    except (OSError, RuntimeError) as error:
        limitation = f"CUDA profiler unavailable ({type(error).__name__}); used CPU ATen events and per-operator CUDA events."
        labels.clear()
        dispatches.clear()
        with torch.profiler.profile(activities=[activities.CPU], record_shapes=True) as trace:
            execute(True)
    events = {event.key: event for event in trace.key_averages() if event.key.startswith("source-op-")}
    attributed = any(event.device_time_total > 0 for event in events.values())
    elapsed = {}
    if not attributed:
        limitation = limitation or "Profiler did not attribute CUDA time to source scopes; used per-operator CUDA events."
        execute(False)
        for label, start, stop in intervals:
            elapsed[label] = elapsed.get(label, 0.0) + start.elapsed_time(stop) * 1000
    rows = []
    for (line, operator, shapes), label in labels.items():
        event = events.get(label)
        if event is not None:
            rows.append({"line": line, "operator": operator, "shapes": [list(shape) for shape in shapes], "calls": event.count,
                         "cuda_us": event.device_time_total if attributed else elapsed.get(label, 0.0),
                         "cpu_us": event.cpu_time_total})
    result = {"rows": sorted(rows, key=lambda item: item["cuda_us"], reverse=True), "limitation": limitation,
              "timing": "pytorch_profiler_cuda_us" if attributed else "cuda_events_per_aten_us", "repeats": repeats}
    if execution:
        device = [event for event in trace.events() if str(event.device_type) == "DeviceType.CUDA"
                  and not event.is_user_annotation]
        transfers = [event for event in device if event.name.casefold().startswith(("memcpy", "memset"))]
        kernels = [event for event in device if event not in transfers]
        result["execution"] = {"dispatches": dispatches, "kernel_count": len(kernels) if device else None,
                               "kernel_cuda_us": sum(event.time_range.elapsed_us() for event in kernels) if device else None,
                               "kernel_names": [event.name for event in kernels] if device else None,
                               "device_copy_or_set_events": len(transfers) if device else None}
    return result


def measure_entry(function, inputs, settings):
    from .benchmark import measure

    block = settings["block_size"]
    return [value / block for value in measure(function, inputs, warmup=settings["warmup"], samples=settings["samples"], block_size=block)]
