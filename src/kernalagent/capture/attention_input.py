"""Portable SDPA input format. Loading metadata requires no PyTorch or pickle."""

import base64
import math
import zlib
from ctypes import string_at

ELEMENT_BYTES = {"bool": 1, "float16": 2, "bfloat16": 2, "float32": 4}
TENSOR_LIMIT = 32 * 1024 * 1024
BACKENDS = {"sdpa_flash": "FLASH_ATTENTION", "sdpa_efficient": "EFFICIENT_ATTENTION",
            "sdpa_cudnn": "CUDNN_ATTENTION", "sdpa_math": "MATH"}
DEFAULT = "torch_builtin"


def deployment_choice(baseline, candidate, supported, verdict):
    default_backend, candidate_backend = supported[baseline], supported[candidate]
    if default_backend == candidate_backend:
        reason = "same_dispatch"
    elif verdict == "候选更快":
        reason = "supported_speedup"
    elif verdict == "候选更慢":
        reason = "candidate_slower"
    else:
        reason = "insufficient_evidence"
    selected = candidate if reason == "supported_speedup" else baseline
    return {"recommended_request": selected, "recommended_backend": supported[selected],
            "candidate_backend": candidate_backend, "deployment_reason": reason}


def describe(tensor):
    return {"shape": list(tensor.shape), "stride": list(tensor.stride()),
            "dtype": str(tensor.dtype).removeprefix("torch.")}


def tensor_bytes(tensor):
    contiguous = tensor.detach().cpu().contiguous()
    return string_at(contiguous.data_ptr(), contiguous.numel() * contiguous.element_size())


def pack_tensor(tensor):
    data = tensor_bytes(tensor)
    return {**describe(tensor), "data": base64.b64encode(zlib.compress(data, level=6)).decode("ascii")}


def tensor_size(spec, *, ranks=range(2, 5)):
    if not isinstance(spec, dict) or set(spec) != {"shape", "stride", "dtype", "data"}:
        raise ValueError("invalid SDPA tensor descriptor")
    shape, stride = spec["shape"], spec["stride"]
    if (not isinstance(shape, list) or len(shape) not in ranks or
        not isinstance(stride, list) or len(stride) != len(shape) or
        any(type(x) is not int or x <= 0 for x in shape) or
        any(type(x) is not int or x < 0 for x in stride) or
        not isinstance(spec["dtype"], str) or spec["dtype"] not in ELEMENT_BYTES or not isinstance(spec["data"], str)):
        raise ValueError("invalid SDPA tensor dimensions, dtype or stride")
    width = ELEMENT_BYTES[spec["dtype"]]
    size = math.prod(shape) * width
    span = 1 + sum((n - 1) * k for n, k in zip(shape, stride))
    if max(size, span * width, len(spec["data"])) > TENSOR_LIMIT:
        raise ValueError("SDPA replay tensor exceeds the portable input limit")
    occupied = 1
    for step, count in sorted(zip(stride, shape)):
        if count > 1 and step:
            if step < occupied:
                raise ValueError("overlapping SDPA tensor layout")
            occupied += (count - 1) * step
    return size


def tensor_payload(spec, *, ranks=range(2, 5)):
    size = tensor_size(spec, ranks=ranks)
    try:
        stream = zlib.decompressobj()
        content = stream.decompress(base64.b64decode(spec["data"], validate=True), size + 1)
    except (ValueError, zlib.error) as error:
        raise ValueError("invalid replay tensor payload") from error
    if len(content) != size or not stream.eof or stream.unused_data:
        raise ValueError("replay tensor payload size differs from its descriptor")
    return content


def unpack_tensor(spec, device, *, ranks=range(2, 5)):
    import torch

    content = tensor_payload(spec, ranks=ranks)
    dtype = getattr(torch, spec["dtype"])
    shape, stride = spec["shape"], spec["stride"]
    logical = torch.frombuffer(bytearray(content), dtype=dtype).reshape(shape)
    extent = [1 if step == 0 else n for n, step in zip(shape, stride)]
    if extent != shape:
        reduced = logical[tuple(slice(n) for n in extent)]
        if not torch.equal(reduced.expand(shape), logical):
            raise ValueError("zero-stride SDPA tensor contains non-broadcast values")
        logical = reduced
    tensor = torch.empty_strided(extent, stride, dtype=dtype, device=device)
    tensor.copy_(logical)
    return tensor.as_strided(shape, stride)


def validate_input(document, shape, dtype):
    if not isinstance(document, dict) or document.get("format") != "sdpa_replay_v1":
        raise ValueError("attention requires an sdpa_replay_v1 input")
    tensors, flags, workload = (document.get(key) for key in ("tensors", "sdpa", "workload"))
    if (not isinstance(tensors, dict) or set(tensors) - {"q", "k", "v", "mask", "output"} or
        {"q", "k", "v", "output"} - tensors.keys() or not isinstance(flags, dict) or
        set(flags) != {"is_causal", "enable_gqa", "scale"} or
        any(type(flags[key]) is not bool for key in ("is_causal", "enable_gqa")) or
        type(flags["scale"]) not in (float, int) or not math.isfinite(flags["scale"]) or flags["scale"] <= 0 or
        not isinstance(workload, dict) or not isinstance(workload.get("model"), str)):
        raise ValueError("incomplete SDPA replay tensors, arguments or workload")
    for spec in tensors.values():
        tensor_size(spec)
    q, k, v, output = (tensors[key] for key in ("q", "k", "v", "output"))
    hq, hk, lq, lk = q["shape"][1], k["shape"][1], q["shape"][-2], k["shape"][-2]
    if (len(q["shape"]) != 4 or len(k["shape"]) != 4 or q["shape"] != list(shape) or
        v["shape"] != k["shape"] or output["shape"] != q["shape"] or
        any(spec["dtype"] != dtype for spec in (q, k, v, output)) or q["shape"][0] != k["shape"][0] or
        q["shape"][-1] != k["shape"][-1] or hq % hk or (hq != hk and not flags["enable_gqa"])):
        raise ValueError("Q/K/V shapes, dtype or GQA heads differ from the SDPA case")
    mask = tensors.get("mask")
    if mask:
        extents = [q["shape"][0], hq, lq, lk]
        if (mask["dtype"] not in ("bool", dtype, "float32") or
            any(n not in (1, limit) for n, limit in zip(reversed(mask["shape"]), reversed(extents)))):
            raise ValueError("SDPA mask does not broadcast to the score shape")
    if workload.get("stage") == "decode":
        if lq != 1 or lk <= lq or flags["is_causal"]:
            raise ValueError("cached single-token decode requires the original mask or unrestricted valid cache keys")
    elif workload.get("stage") != "prefill" or lq != lk or (not flags["is_causal"] and not mask):
        raise ValueError("prefill requires a square causal input or the captured explicit mask")


def restore_inputs(document, device):
    tensors = document["tensors"]
    inputs = tuple(unpack_tensor(tensors[key], device) for key in ("q", "k", "v"))
    if "mask" in tensors:
        inputs += (unpack_tensor(tensors["mask"], device),)
    return inputs
