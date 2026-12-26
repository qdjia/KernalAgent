"""Input generation, source-line profiling and full-entry CUDA timing."""

import hashlib
import math
import re
import sys

from kernelagent.capture.attention_input import tensor_bytes, tensor_payload
from kernelagent.capture.replay import capture_metadata, captured_digests, restore_arguments, restore_capture
from kernelagent.optimization.rules import parse_entry
from kernelagent.analysis.graph import Invocation, UnsupportedGraph, VERSION
from kernelagent.benchmarking.pair import fingerprint

DTYPES = {"float16", "bfloat16", "float32", "bool", "int64"}


def packed_matrix(spec):
    return tensor_payload(dict(shape=spec["shape"], stride=[spec["shape"][1], 1],
                               dtype=spec["dtype"], data=spec["data"]))


def validate_inputs(raw, source, entry):
    _, function = parse_entry(source, entry)
    count = len(function.args.posonlyargs) + len(function.args.args)
    settings = {"warmup": 20, "samples": 35, "block_size": 4, "rounds": 3, "rtol": 0.001, "atol": 0.0001}
    if not isinstance(raw, dict) or set(raw) - (settings.keys() | {"scenarios", "final"}):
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
    if "final" in raw:
        if len(cases) != 2 or not isinstance(raw["final"], dict) or [c.get("name") for c in cases if isinstance(c, dict)] != ["visible", "selection"] or raw["final"].get("name") != "final":
            raise ValueError("expected visible, selection and final inputs")
        cases = [*cases, raw["final"]]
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
            if isinstance(spec, dict) and set(spec) == {"scalar"}:
                if type(spec["scalar"]) not in (float, bool, int) or not math.isfinite(spec["scalar"]):
                    raise ValueError(f"{label}: invalid scalar")
                continue
            if not isinstance(spec, dict) or set(spec) - {"distribution", "high", "layout", "data"} != {"shape", "dtype", "device"}:
                raise ValueError(f"{label}: each argument requires shape, dtype and device")
            shape, dtype = spec["shape"], spec["dtype"]
            if spec["device"] != "cuda" or not isinstance(dtype, str) or dtype not in DTYPES:
                raise ValueError(f"{label}: use CUDA and a supported dtype: {', '.join(sorted(DTYPES))}")
            if not isinstance(shape, list) or not 1 <= len(shape) <= 5 or any(type(n) is not int or n < 1 for n in shape):
                raise ValueError(f"{label}: shape requires 1–5 positive integer dimensions")
            if spec.get("layout", "contiguous") not in ("contiguous", "strided"):
                raise ValueError("invalid input layout")
            if "data" in spec:
                if len(spec) != 4 or len(shape) != 2 or dtype not in ("float16", "float32") or "final" not in raw:
                    raise ValueError("expected a contiguous replay matrix with independent inputs")
                packed_matrix(spec)
            dist = spec.get("distribution", "normal")
            if dtype == "int64":
                if dist != "index" or type(spec.get("high")) is not int or not 0 < spec["high"] < 2**63:
                    raise ValueError("integer index requires a positive exclusive high")
            elif "high" in spec or dist not in ("normal", "positive", "nonzero", "probability", "uniform") or (dtype == "bool" and dist != "normal"):
                raise ValueError("invalid distribution")
            total += (8 if dtype == "int64" else 4) * math.prod(shape) * (2 if spec.get("layout") == "strided" else 1)
        if not total:
            raise ValueError("at least one CUDA tensor required")
        if total > 128 * 1024 * 1024:
            raise ValueError(f"{label}: generated inputs exceed 128 MiB")
        normalized.append(case)
    if "final" in raw:
        if any("capture" in c for c in normalized) or len({c["seed"] for c in normalized}) != 3:
            raise ValueError("independent inputs require three distinct seeds")
        settings["final"] = normalized.pop()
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


def inputs_for(case, device="cuda"):
    import torch

    generator = torch.Generator(device="cpu").manual_seed(case["seed"])
    values, digests = [], []
    for spec in case["args"]:
        if "scalar" in spec:
            values.append(spec["scalar"])
            digests.append(fingerprint(spec["scalar"]))
            continue
        shape, dtype = spec["shape"], spec["dtype"]
        dist = spec.get("distribution")
        if "data" in spec:
            cpu = torch.frombuffer(bytearray(packed_matrix(spec)), dtype=getattr(torch, dtype)).reshape(shape)
        elif dtype == "int64":
            cpu = torch.randint(spec["high"], shape, generator=generator)
        else:
            raw = torch.randn(shape, dtype=torch.float32, generator=generator)
            if dist == "positive":
                raw = raw.abs() + .125
            elif dist == "nonzero":
                raw = torch.where(raw >= 0, raw + .125, raw - .125)
            elif dist == "probability":
                raw = raw.softmax(-1)
            elif dist == "uniform":
                raw = torch.rand(shape, generator=generator) * 2 - 1
            cpu = raw.gt(0) if dtype == "bool" else raw.to(getattr(torch, dtype))
        digests.append(hashlib.sha256(tensor_bytes(cpu)).hexdigest())
        value = cpu.to(device)
        if spec.get("layout") == "strided":
            value = value.repeat_interleave(2, dim=-1)[..., ::2]
        values.append(value)
    return tuple(values), digests


def verify_materialized(case, args, actual, expected):
    """Bind the tensors actually passed to the entry, independent of generator metadata."""
    import torch

    if actual != expected:
        raise ValueError(f"{case['name']} input digest differs")
    for arg, spec, digest in zip(args, case["args"], expected, strict=True):
        if "scalar" in spec:
            matches = not isinstance(arg, torch.Tensor) and fingerprint(arg) == digest
        else:
            shape = spec["shape"]
            stride = torch.empty(shape, device="meta").stride()
            if spec.get("layout") == "strided":
                stride = tuple(s * 2 for s in stride)
            matches = (isinstance(arg, torch.Tensor) and arg.device.type == spec["device"]
                       and arg.dtype == getattr(torch, spec["dtype"]) and list(arg.shape) == shape
                       and arg.stride() == stride and arg.storage_offset() == 0
                       and hashlib.sha256(tensor_bytes(arg)).hexdigest() == digest)
        if not matches:
            raise ValueError(f"{case['name']} input differs from frozen content or layout")


MAX_WITNESSES = 8
VARIANTS = 8


def tensor_case(inputs):
    import torch

    return dict(args=[{} if isinstance(x, torch.Tensor) else {"scalar": x} for x in inputs])


def witness_indices(case):
    return [i for i, arg in enumerate(case["args"]) if "scalar" not in arg and arg.get("high") != 1]


def replacement(x, case, index, variant):
    """One changed argument. Generate and hash on CPU, including for CUDA replay."""
    import torch

    spec = case["args"][index]
    if x.dtype == torch.bool:
        value = ~x if variant == 0 else x.clone()
        if variant:
            value.flatten()[variant % x.numel()].logical_not_()
    elif "high" in spec:
        value = (x + 1 + variant) % spec["high"]
    elif x.is_floating_point() and "seed" in case:
        seed = case["seed"] ^ (0x51A7E + index + variant * MAX_WITNESSES)
        (value,), (digest,) = inputs_for(dict(args=[{k: v for k, v in spec.items() if k != "data"}], seed=seed), "cpu")
        return value, digest
    elif x.is_floating_point():
        value = torch.where(x == .5, x * .5, x * .75 + .125)
    else:
        return None, None
    return value, hashlib.sha256(tensor_bytes(value)).hexdigest() if x.device.type == "cpu" else None


def witness_plan(settings, digests, *, sealed=None):
    """Reserve whole samples, never individual shared weights, scalars or indices."""
    reserved = {tuple(values) for values in digests.values()}
    plan = {}
    for case in [*settings["scenarios"], settings["final"]]:
        name = case["name"]
        rows = plan[name] = []
        if sealed is None:
            args, actual = inputs_for(case, "cpu")
            if actual != digests[name]:
                raise ValueError("input changed before witness planning")
        else:
            for spec, digest in zip(case["args"], digests[name], strict=True):
                if "data" in spec and hashlib.sha256(packed_matrix(spec)).hexdigest() != digest:
                    raise ValueError("replayed matrix digest differs")
            indexed = {r["index"]: r for r in sealed[name]}
        for index in witness_indices(case)[:MAX_WITNESSES]:
            if sealed is None:
                choices = ((v, replacement(args[index], case, index, v)[1]) for v in range(VARIANTS))
            elif index in indexed:
                row = indexed[index]
                choices = [(row["variant"], row["digest"])]
            else:
                continue
            for variant, digest in choices:
                if type(variant) is not int or not 0 <= variant < VARIANTS or not re.fullmatch("[0-9a-f]{64}", digest):
                    raise ValueError("invalid alternate input commitment")
                sample = list(digests[name])
                sample[index] = digest
                if tuple(sample) not in reserved:
                    reserved.add(tuple(sample))
                    rows.append(dict(index=index, variant=variant, digest=digest))
                    break
    if sealed is not None and fingerprint(plan) != fingerprint(sealed):
        raise ValueError("alternate validation plan differs")
    return plan


def validation_case(plan, case):
    if "alternates" in plan:
        return dict(case, witnesses=plan["alternates"][case["name"]])
    return case


def alternatives(inputs, case):
    import torch

    case = case or tensor_case(inputs)
    rows = case.get("witnesses")
    if rows is None:
        rows = [dict(index=i, variant=0) for i in witness_indices(case)[:MAX_WITNESSES]]
    originals = inputs
    if "witnesses" in case and any(not inputs[r["index"]].is_floating_point() for r in rows):
        originals, _ = inputs_for(case, "cpu")
    for row in rows:
        i = row["index"]
        x = inputs[i]
        if any(n > 1 and s == 0 for n, s in zip(x.shape, x.stride())):
            continue
        value, digest = replacement(originals[i], case, i, row["variant"])
        if "digest" in row and row["digest"] != digest:
            raise ValueError("alternate input fingerprint changed")
        if value is None:
            continue
        other = torch.empty_strided(x.shape, x.stride(), device=x.device, dtype=x.dtype)
        other.copy_(value)
        if not torch.equal(other, x):
            yield i, (*inputs[:i], other, *inputs[i+1:])


def load_entry(source, filename, entry, *, kernel=None):
    namespace = {"__name__": kernel or "kernelagent_user_source", "__file__": str(filename)}
    exec(compile(source, str(filename), "exec"), namespace)
    return namespace[entry]


class OutputMismatch(ValueError):
    def __init__(self, kind, detail):
        super().__init__(detail)
        self.kind = kind


def _tensor_output(value, input_pointers, output_storages):
    import torch

    if isinstance(value, torch.Tensor):
        if value.layout != torch.strided:
            raise OutputMismatch("layout", "output tensor must have strided layout")
        if (value.is_floating_point() or value.is_complex()) and not torch.isfinite(value).all().item():
            raise OutputMismatch("nonfinite", "output tensor contains non-finite values")
        # Canonical storage groups span all leaves, including empty tensors.
        storage = value.untyped_storage()._cdata
        group = input_pointers.get(storage)
        if group is None:
            group = ("output", output_storages.setdefault(storage, len(output_storages)))
        return ("tensor", value.clone(), str(value.device), group, value.stride(), value.storage_offset())
    if type(value) in (list, tuple):
        return (type(value).__name__, [_tensor_output(item, input_pointers, output_storages) for item in value])
    if type(value) is dict and all(type(key) is str for key in value):
        return ("dict", {key: _tensor_output(item, input_pointers, output_storages) for key, item in value.items()})
    if value is None or type(value) in (str, bool, int, float):
        if type(value) is float and not math.isfinite(value):
            raise OutputMismatch("nonfinite", "scalar output is non-finite")
        return (type(value).__name__, value)
    raise OutputMismatch("structure", f"unsupported output structure: {type(value).__name__}")


class InvalidInput(ValueError):
    """A source/input mismatch that retrying the same task cannot resolve."""


def input_failure(exc):
    import torch

    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return "oom"
    if isinstance(exc, ImportError):
        return "dependency"
    if isinstance(exc, IndexError):
        return "index"
    text = str(exc).lower()
    if not isinstance(exc, RuntimeError):
        return "domain" if "non-finite" in text else "source"
    for kind, signals in (
        ("layout", ("stride", "contiguous")),
        ("reshape", ("invalid for input of size",)),
        ("dtype", ("dtype", "scalar type")),
        ("matrix", ("mat1 and mat2", "batch2")),
        ("broadcast", ("size of tensor", "broadcast", "non-singleton dimension")),
        ("rank", ("dimension out of range", "dimensions")),
        ("index", ("out of bounds", "index out")),
    ):
        if any(signal in text for signal in signals):
            return kind
    return "execution"


def snapshot_output(output, inputs):
    import torch

    pointers = {v.untyped_storage()._cdata: i for i, v in enumerate(inputs) if isinstance(v, torch.Tensor)}
    return _tensor_output(output, pointers, {})


def checked_call(function, inputs, *, retain=False):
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
            raise OutputMismatch("mutation", "entry mutated an input tensor")
    if not torch.equal(cpu_rng, torch.get_rng_state()) or any(not torch.equal(state, torch.cuda.get_rng_state(device))
                                                            for device, state in gpu_rng.items()):
        raise OutputMismatch("rng", "entry consumed random state")
    snapshot = snapshot_output(output, inputs)
    return (snapshot, output) if retain else snapshot


def check_reference(actual, reference, settings):
    return compare_result(_tensor_output(reference, {}, {}), actual, settings)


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
        raise OutputMismatch("structure", f"output structure changed: expected {kind}, got {other}")
    if kind == "tensor" and left.shape != right.shape:
        raise OutputMismatch("shape", f"output shape changed: expected {tuple(left.shape)}, got {tuple(right.shape)}")
    if metadata != candidate_meta:
        fields = ("device", "alias", "stride", "offset")
        field = next(k for k, a, b in zip(fields, metadata, candidate_meta) if a != b)
        raise OutputMismatch(field, f"output metadata (device, input alias, output alias, stride, offset) changed: expected {tuple(metadata)}, got {tuple(candidate_meta)}")
    if kind == "tensor":
        if left.dtype != right.dtype:
            raise OutputMismatch("dtype", f"output dtype changed: {left.dtype} != {right.dtype}")
        error = 0.0
        if left.is_floating_point() or left.is_complex():
            try:
                torch.testing.assert_close(left, right, rtol=rtol, atol=atol)
            except AssertionError as error:
                raise OutputMismatch("numeric", str(error)) from error
            if left.numel():
                common_dtype = torch.complex128 if left.is_complex() else torch.float64
                error = (left.to(common_dtype) - right.to(common_dtype)).abs().max().item()
        elif not torch.equal(left, right):
            raise OutputMismatch("exact", f"{left.dtype} output must match exactly")
        if errors is not None:
            errors.append(error)
        return error
    if kind in ("tuple", "list", "dict"):
        if len(left) != len(right) or (kind == "dict" and tuple(left) != tuple(right)):
            raise OutputMismatch("structure", "output container keys, order or length changed")
        pairs = ((left[key], right[key]) for key in left) if kind == "dict" else zip(left, right)
        return max((compare_outputs(a, b, rtol, atol, errors=errors) for a, b in pairs), default=0.0)
    if left != right:
        raise OutputMismatch("scalar", "non-tensor output changed")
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


def profile_entry(function, filename, inputs, *, repeats=3, execution=False, graph=False, graph_version=VERSION):
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_leaves

    from contextlib import contextmanager
    from time import perf_counter

    from kernelagent.analysis.activity import capture_trace, read_trace

    labels, dispatches, invocations = {}, [], []

    observation = failure_reason = None
    capture_ms = 0.0

    @contextmanager
    def observe():
        # Guard only metadata collection. Never swallow the actual ATen call.
        nonlocal failure_reason, capture_ms
        start = perf_counter()
        try:
            yield
        except UnsupportedGraph as error:
            failure_reason = str(error)
        except RuntimeError as error:
            raise ValueError(f"graph metadata at dispatch {ordinal}: {error}") from error
        capture_ms += (perf_counter() - start) * 1000

    class Capture(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            nonlocal ordinal
            frame = sys._getframe(1)
            line = None
            while frame:
                if frame.f_code.co_filename == str(filename):
                    line = frame.f_lineno
                    break
                frame = frame.f_back
            operator = str(func)
            shapes = tuple(tuple(arg.shape) for arg in args if isinstance(arg, torch.Tensor))
            ordinal += 1
            key = (line, operator, shapes, ordinal if graph else None)
            label = labels.setdefault(key, f"source-op-{len(labels) + 1}")
            with torch.profiler.record_function(label):
                output = func(*args, **(kwargs or {}))
            if graph and not failure_reason:
                with observe():
                    invocation.operation(func, line, args, kwargs or {}, output)
            if execution:
                storage = {arg.untyped_storage().data_ptr() for arg in tree_leaves((args, kwargs))
                           if isinstance(arg, torch.Tensor)}
                dispatches.append({"line": line, "operator": operator,
                                   "distinct_outputs": [{"shape": list(arg.shape), "dtype": str(arg.dtype)}
                                                        for arg in tree_leaves(output) if isinstance(arg, torch.Tensor)
                                                        and arg.untyped_storage().data_ptr() not in storage]})
            return output

    with capture_trace() as (trace, failure):
        for _ in range(repeats):
            ordinal = 0
            if graph and not failure_reason:
                with observe():
                    invocation = Invocation(inputs, graph_version)
            with Capture():
                result = function(*inputs)
            if graph and not failure_reason:
                with observe():
                    current = invocation.finish(result)
                    if observation is not None and current != observation:
                        failure_reason = "dataflow changed between profiler repetitions"
                    observation = current
            if execution:
                invocations.append(dispatches)
                dispatches = []
            del result
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    data = read_trace(trace, set(labels.values()))
    rows = []
    for (line, operator, shapes, index), label in labels.items():
        if label not in data["scopes"]:
            failure_reason = "missing dispatch scope in Kineto"
            continue
        row = {"line": line, "operator": operator, "shapes": [list(shape) for shape in shapes], **data["scopes"][label]}
        if graph:
            row["node"] = f"n{index}"
        rows.append(row)
    records = data["activities"]
    result = {"rows": sorted(rows, key=lambda item: item["cuda_us"] or 0, reverse=True),
              "activities": records, "limitation": failure or data["limitation"],
              "timing": "kineto_linked_activity_us", "repeats": repeats}
    if graph:
        if any(row["calls"] != repeats for row in rows):
            failure_reason = failure_reason or "incomplete dispatch scopes across profiler repetitions"
        if graph_version != 1:
            result["graph_version"] = graph_version
            result["device"] = str(next(x.device for x in inputs if isinstance(x, torch.Tensor)))
        result["capture_ms"] = capture_ms
        result["graph"] = {"reason": failure_reason} if failure_reason else observation
    if execution:
        result["execution"] = {"invocations": invocations, **execution_totals(records)}
    return result


def execution_totals(records):
    kernels = [event for event in records if event["kind"] == "kernel"]
    return {"kernel_count": len(kernels) if records else None,
            "kernel_cuda_us": sum(event["duration_us"] for event in kernels) if records else None,
            "kernel_names": [event["name"] for event in kernels] if records else None,
            "device_copy_or_set_events": len(records) - len(kernels) if records else None}


def measure_entry(function, inputs, settings, *, costs=None, observe=None):
    from kernelagent.benchmarking.timing import measure

    block = settings["block_size"]
    samples = measure(function, inputs, warmup=settings["warmup"], samples=settings["samples"],
                      block_size=block, costs=costs, observe=observe)
    return [value / block for value in samples]
