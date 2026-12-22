"""Validate and restore self-contained captured arguments for source experiments."""

import hashlib
import math
import re

from kernelagent.capture.attention_input import ELEMENT_BYTES, tensor_payload, unpack_tensor
from kernelagent.benchmarking.pair import fingerprint

FORMAT = "operator_replay_v1"
RANKS = range(1, 6)
MAX_INPUT_SPEC = 16 * 1024 * 1024


def tensor_metadata(spec):
    content = tensor_payload(spec, ranks=RANKS)
    return {**{key: spec[key] for key in ("shape", "stride", "dtype")}, "sha256": hashlib.sha256(content).hexdigest()}


def capture_metadata(capture, count, source_hash):
    if not isinstance(capture, dict) or set(capture) != {"format", "args", "output", "workload"} or capture["format"] != FORMAT:
        raise ValueError(f"captured scenario requires {FORMAT}, args, output and workload")
    args, workload = capture["args"], capture["workload"]
    if not isinstance(args, list) or len(args) != count:
        raise ValueError(f"captured positional argument count must be {count}")
    required = ("model", "revision", "stage", "upstream_symbol", "upstream_url", "prompt_source")
    if (not isinstance(workload, dict) or any(not isinstance(workload.get(key), str) or not workload[key].strip() for key in required)
            or type(workload.get("layer")) is not int or workload["layer"] < 0):
        raise ValueError("captured workload requires model, revision, layer, stage, upstream operator and prompt source")
    if workload.get("source_sha256") != source_hash:
        raise ValueError("captured workload source fingerprint differs from the submitted source")
    if not re.fullmatch(r"https://[^\s]+", workload["upstream_url"]):
        raise ValueError("captured workload requires an HTTPS upstream source URL")
    metadata = []
    for arg in args:
        if isinstance(arg, dict) and set(arg) == {"tensor"}:
            spec = tensor_metadata(arg["tensor"])
            metadata.append({**spec, "device": "cuda"})
        elif isinstance(arg, dict) and set(arg) == {"scalar"}:
            value = arg["scalar"]
            if not (value is None or type(value) is bool or (type(value) is int and -(2**63) <= value < 2**63)
                    or (type(value) is float and math.isfinite(value))):
                raise ValueError("captured scalar must be null, bool, signed 64-bit int or finite float")
            metadata.append({"scalar": value})
        else:
            raise ValueError("captured arguments must contain one tensor or scalar")
    if all("scalar" in spec for spec in metadata):
        raise ValueError("captured scenario requires a CUDA tensor argument")
    reference = capture["output"]
    if isinstance(reference, dict) and set(reference) == {"tuple"}:
        leaves = reference["tuple"]
        if not isinstance(leaves, list) or len(leaves) != 2:
            raise ValueError("captured tuple must contain two tensor outputs")
        labels = workload.get("outputs")
        if not isinstance(labels, list) or len(labels) != 2 or any(not isinstance(label, str) or not label.strip() for label in labels):
            raise ValueError("captured tuple requires two output names in workload.outputs")
        outputs = [tensor_metadata(spec) for spec in leaves]
        output = {"tuple": outputs}
    else:
        output = tensor_metadata(reference)
        outputs = [output]
    span = sum((1 + sum((n - 1) * k for n, k in zip(spec["shape"], spec["stride"]))) * ELEMENT_BYTES[spec["dtype"]]
               for spec in [*metadata, *outputs] if "stride" in spec)
    if span > 128 * 1024 * 1024:
        raise ValueError("captured arguments and output exceed 128 MiB of storage")
    return {"args": metadata, "capture": {"format": FORMAT, "workload": workload, "output": output}}


def captured_digests(case):
    # Includes dtype/stride even when two captures encode identical logical bytes.
    return [fingerprint(spec) for spec in case["args"]]


def restore_arguments(document, device="cuda"):
    return tuple(unpack_tensor(arg["tensor"], device, ranks=RANKS) if "tensor" in arg else arg["scalar"]
                 for arg in document["args"])


def restore_capture(document, device="cuda"):
    args = restore_arguments(document, device)
    output = document["output"]
    reference = (tuple(unpack_tensor(spec, device, ranks=RANKS) for spec in output["tuple"])
                 if "tuple" in output else unpack_tensor(output, device, ranks=RANKS))
    return args, reference
