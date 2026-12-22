"""Observed eager dataflow and deterministic, offline source opportunity analysis."""

import math
from collections import Counter, defaultdict

from kernelagent.analysis.activity import activity_stats
from kernelagent.capture.attention_input import ELEMENT_BYTES
from kernelagent.benchmarking.pair import fingerprint

VERSION = 2


class UnsupportedGraph(ValueError):
    """The operation ran, but its dataflow cannot be represented reliably."""


class Invocation:
    """One eager call. Weak identity for live Tensor objects, weak storage handles for views."""

    def __init__(self, inputs, version=VERSION):
        from torch.utils.weak import WeakIdKeyDictionary

        self.version = version
        self.refs = WeakIdKeyDictionary()
        self.storage = {}
        self.values = {}
        self.nodes = []
        self.inputs = [self.record(x, f"i{i}") for i, x in enumerate(inputs)]

    def record(self, value, name):
        import torch
        from torch.multiprocessing.reductions import StorageWeakRef

        if not isinstance(value, torch.Tensor):
            if isinstance(value, float) and not math.isfinite(value):
                return str(value)
            if value is None or isinstance(value, (str, float, int, bool)):
                return value
            if isinstance(value, (torch.dtype, torch.device, torch.memory_format, torch.layout)):
                return str(value)
            raise UnsupportedGraph(f"unsupported argument {type(value).__name__}")
        if name is None:
            ref = self.refs.get(value)
            if ref is None:
                raise UnsupportedGraph("tensor producer outside the observed entry")
            return {"ref": ref}
        if value.layout != torch.strided:
            raise UnsupportedGraph(f"unsupported tensor layout {value.layout}")
        if str(value.dtype)[6:] not in WIDTHS:
            raise UnsupportedGraph(f"unsupported tensor dtype {value.dtype}")
        storage = self.storage.setdefault(StorageWeakRef(value.untyped_storage()), name)
        self.values[name] = {
            "shape": list(value.shape),
            "stride": list(value.stride()),
            "offset": value.storage_offset(),
            "dtype": str(value.dtype),
            "device": str(value.device),
            "contiguous": value.is_contiguous(),
            "element_bytes": value.element_size(),
            "storage": storage,
        }
        self.refs[value] = name
        return {"ref": name}

    def encode(self, value):
        # Encode every container, including user dictionaries, before serializing.
        if self.version == 1:
            from torch.utils._pytree import tree_map

            return tree_map(lambda x: self.record(x, None), value)
        if isinstance(value, dict):
            return {"dict": [[k, self.encode(v)] for k, v in value.items()]}
        if isinstance(value, (tuple, list)):
            return {"tuple" if isinstance(value, tuple) else "list": [self.encode(v) for v in value]}
        return self.record(value, None)

    def operation(self, func, line, args, kwargs, output):
        import torch
        from torch.utils._pytree import tree_leaves

        if func._schema.is_mutable:
            raise UnsupportedGraph(f"mutable operation {func} at line {line}, alias versions unknown")
        key = f"n{len(self.nodes) + 1}"
        arguments = [[self.encode(x) for x in args], self.encode(kwargs)]
        outputs = []
        for i, t in enumerate(tree_leaves(output)):
            if not isinstance(t, torch.Tensor):
                raise UnsupportedGraph(f"scalar extracted by {func} at line {line}, dataflow unknown")
            outputs.append(self.record(t, f"{key}.{i}")["ref"])
        self.nodes.append(
            {
                "id": key,
                "operator": str(func),
                "line": line,
                "arguments": arguments,
                "outputs": outputs,
                "pointwise": torch.Tag.pointwise in func.tags,
                "random": torch.Tag.nondeterministic_seeded in func.tags,
            }
        )

    def finish(self, result):
        return {
            "inputs": self.inputs,
            "nodes": self.nodes,
            "values": self.values,
            "returns": self.encode(result),
        }


def references(tree, *, version=VERSION, container=True):
    """Visit tensor leaves in order, preserving repeated returns and ignoring dictionary keys."""
    if isinstance(tree, dict):
        if set(tree) == {"ref"}:
            if not isinstance(tree["ref"], str):
                raise ValueError("ambiguous tensor reference")
            yield tree["ref"]
            return
        if version == 1:
            children = tree.values()
        elif set(tree) == {"dict"}:
            pairs = tree["dict"]
            if not isinstance(pairs, list) or any(
                not isinstance(p, list) or len(p) != 2 or type(p[0]) is not str for p in pairs
            ):
                raise ValueError("invalid dictionary entries")
            children = dict(pairs).values()
            if len(children) != len(pairs):
                raise ValueError("duplicate dictionary keys")
        elif set(tree) in ({"tuple"}, {"list"}):
            children = next(iter(tree.values()))
            if not isinstance(children, list):
                raise ValueError("invalid sequence")
        else:
            raise ValueError("unknown graph container")
    elif isinstance(tree, (tuple, list)):
        if version != 1 and not container:
            raise ValueError("untagged graph container")
        children = tree
    else:
        if isinstance(tree, float) and not math.isfinite(tree):
            raise ValueError("non-finite scalar")
        return
    for item in children:
        yield from references(item, version=version, container=isinstance(tree, (list, tuple)))


WIDTHS = {
    **ELEMENT_BYTES,
    "int64": 8,
    "int32": 4,
    "int16": 2,
    "uint8": 1,
    "int8": 1,
    "float64": 8,
    "uint16": 2,
    "uint32": 4,
    "uint64": 8,
    "complex32": 4,
    "complex64": 8,
    "complex128": 16,
}
VIEWS = {
    "view",
    "_unsafe_view",
    "transpose",
    "t",
    "permute",
    "expand",
    "slice",
    "select",
    "detach",
    "squeeze",
    "unsqueeze",
    "as_strided",
    "alias",
    "split",
    "unbind",
}


def valid_dims(dims):
    return isinstance(dims, list) and all(type(n) is int and n >= 0 for n in dims)


def check_layout(meta):
    shape, stride = meta["shape"], meta["stride"]
    if (
        not valid_dims(shape)
        or not valid_dims(stride)
        or len(shape) != len(stride)
        or type(meta["offset"]) is not int
        or meta["offset"] < 0
        or type(meta["element_bytes"]) is not int
        or meta["element_bytes"] <= 0
        or not isinstance(meta["dtype"], str)
        or not meta["dtype"].startswith("torch.")
        or WIDTHS.get(meta["dtype"][6:]) != meta["element_bytes"]
    ):
        raise ValueError("invalid tensor shape, stride, offset or dtype width")
    # Singleton axes may carry arbitrary strides. Empty strided tensors are contiguous.
    dense, step, contiguous = [], 1, True
    for n, actual in zip(reversed(shape), reversed(stride)):
        dense.append(step)
        contiguous &= n == 1 or actual == step
        step *= n
    if meta["contiguous"] is not (step == 0 or contiguous):
        raise ValueError("inconsistent tensor contiguity")
    return dense[::-1]


def validated_inputs(graph, arguments, device):
    """Generated inputs use dense storage or every second element. Captures specify exact strides."""
    values = graph["values"]
    dense = {ref: check_layout(meta) for ref, meta in values.items()}
    seen = set()
    for i, (item, arg) in enumerate(zip(graph["inputs"], arguments, strict=True)):
        if "scalar" in arg:
            if type(item) is not type(arg["scalar"]) or item != arg["scalar"]:
                raise ValueError("graph scalar differs from input")
            continue
        key = f"i{i}"
        meta = values[key]
        factor = 2 if arg.get("layout") == "strided" else 1
        stride = arg.get("stride", [n * factor for n in dense[key]])
        if (
            item != {"ref": key}
            or meta["shape"] != arg["shape"]
            or meta["dtype"] != "torch." + arg["dtype"]
            or meta["stride"] != stride
            or meta["storage"] != key
            or meta["offset"] != 0
            or meta["device"] != device
        ):
            raise ValueError("graph tensor differs from input")
        seen.add(key)
    return seen


def dataflow(graph, rows, arguments, version, device):
    """Validate topological order. Count consumer operations, not argument occurrences."""
    values = graph["values"]
    seen = validated_inputs(graph, arguments, device)
    consumers = defaultdict(set)
    nodes, types = {}, {}
    for index, node in enumerate(graph["nodes"], 1):
        key = node["id"]
        row = rows[key]
        if key != f"n{index}" or node["operator"] != row["operator"] or node["line"] != row["line"]:
            raise ValueError("dispatch identity differs from graph")
        if any(type(node[tag]) is not bool for tag in ("pointwise", "random")) or type(node["line"]) is not type(
            row["line"]
        ):
            raise ValueError("invalid dispatch metadata")
        nodes[key] = node
        positional, kwargs = node["arguments"]
        if not isinstance(positional, list) or not isinstance(kwargs, dict) or version >= 2 and set(kwargs) != {"dict"}:
            raise ValueError("invalid dispatch argument structure")
        refs = list(references(node["arguments"], version=version))
        for ref in refs:
            if ref not in seen:
                raise ValueError("missing or forward tensor reference")
            consumers[ref].add(key)
        shapes = [values[x["ref"]]["shape"] for x in positional if isinstance(x, dict) and set(x) == {"ref"}]
        if row["shapes"] != shapes:
            raise ValueError("hotspot shapes differ from direct positional tensors")
        namespace, _, operator = node["operator"].partition(".")
        op = types[key] = operator.partition(".")[0] if namespace == "aten" else None
        sources = {values[r]["storage"] for r in refs}
        for j, ref in enumerate(node["outputs"]):
            if ref != f"{key}.{j}":
                raise ValueError("invalid tensor output identity")
            owner = values[ref]["storage"]
            if ((owner != ref or op in VIEWS) and owner not in sources) or (op in COPY and owner != ref):
                raise ValueError("storage differs from dispatch inputs or alias contract")
            seen.add(ref)
            sources.add(owner)
    returned = Counter(references(graph["returns"], version=version, container=False))
    if seen != values.keys() or not returned.keys() <= seen or rows.keys() != nodes.keys():
        raise ValueError("graph and profile references differ")
    facts = {}
    for ref, meta in values.items():
        owner = meta["storage"]
        if values[owner]["device"] != meta["device"]:
            raise ValueError("invalid tensor metadata")
        facts[ref] = {
            "bytes": math.prod(meta["shape"]) * meta["element_bytes"],
            "consumers": sorted(consumers[ref]),
            "returned": ref in returned,
            "alias": owner != ref,
            "input_storage": owner.startswith("i"),
        }
        if version >= 2:
            facts[ref]["return_count"] = returned[ref]
    if version >= 2:
        exposed = {values[r]["storage"] for r in returned}
        for key, op in types.items():
            if op not in COPY:
                continue
            node = nodes[key]
            source = node["arguments"][0][0]["ref"]
            (ref,) = node["outputs"]
            before, after = values[source], values[ref]
            if before["dtype"] != after["dtype"]:
                kind = "cast"
                upstream = facts[source].get("materialization")
                if upstream and upstream["from_dtype"] == after["dtype"]:
                    kind = "roundtrip"
            elif before["stride"] != after["stride"]:
                kind = "layout"
            else:
                kind = "copy"
            facts[ref]["materialization"] = {
                "kind": kind,
                "source": source,
                "from_dtype": before["dtype"],
                "to_dtype": after["dtype"],
                "output_storage": ref in exposed,
            }
            if ref in exposed and before["storage"] in exposed:
                facts[ref]["materialization"]["independent_outputs"] = True
    return nodes, types, facts


def coverage(events, linked):
    result = {}
    for group in ("all", "kernel"):
        ids = {i for i, event in enumerate(events) if group == "all" or event["kind"] == group}
        total = sum(events[i]["duration_us"] for i in sorted(ids))
        known = sum(events[i]["duration_us"] for i in sorted(ids & linked))
        result[group] = {
            "count": len(ids),
            "linked": len(ids & linked),
            "unlinked": len(ids - linked),
            "us": total if ids else None,
            "linked_us": known if ids else None,
            "unlinked_us": total - known if ids else None,
            "count_fraction": len(ids & linked) / len(ids) if ids else None,
            "time_fraction": known / total if total else None,
        }
    return result


REDUCTIONS = {"sum", "mean", "amax", "amin", "max", "min", "prod", "var", "var_mean", "linalg_vector_norm"}
MATRIX = {"mm", "bmm", "addmm", "baddbmm", "mv"}
COPY = {"clone", "_to_copy", "contiguous"}
# Only deterministic mathematical primitives qualify for common-expression reuse.
PURE = {
    "sigmoid",
    "tanh",
    "silu",
    "relu",
    "gelu",
    "exp",
    "log",
    "sqrt",
    "rsqrt",
    "neg",
    "mul",
    "add",
    "sub",
    "div",
    "pow",
    "abs",
    "_to_copy",
}
GUIDANCE = {
    "pointwise": ("合并逐元素提交与中间读写", "保持广播、类型提升、舍入及输出布局"),
    "epilogue": ("尝试矩阵乘法后处理融合，仅计独立后处理", "核对库后端、累加精度、偏置广播与激活支持"),
    "reduction": ("合并归约周围的读写和逐元素操作", "核对归约轴、累加精度、顺序、epsilon、极值稳定性及广播"),
    "layout": ("让下游直接消费现有布局或复用转换结果", "核对别名、连续性、步幅、输出布局与转换精度"),
    "reuse": ("复用具有相同输入和参数的纯计算结果", "保留返回别名、转换精度和可观察副作用"),
}


def regions(nodes, types, values, facts, version, notes):
    """Yield (kind, participating ops, cost-bearing ops, possibly avoidable materializations)."""
    aliases = {v["storage"] for k, v in values.items() if k != v["storage"]}
    edges = {}
    duplicates = defaultdict(list)
    for key, node in nodes.items():
        if len(node["outputs"]) != 1 or node["random"]:
            continue
        ref = node["outputs"][0]
        fact = facts[ref]
        if fact["alias"]:
            continue
        op = types[key]
        if op in COPY:
            if version == 1:
                yield "layout", {key}, {key}, {ref}
            else:
                material = fact["materialization"]
                # An independent return must still exist. Layout changes can be
                # produced directly; a precision conversion cannot simply vanish.
                if material.get("independent_outputs"):
                    continue
                if material["kind"] == "layout" or (
                    material["kind"] == "copy"
                    and not material["output_storage"]
                    and ref not in aliases
                    and len(fact["consumers"]) == 1
                ):
                    yield "layout", {key}, {key}, {ref}
        if op in PURE and ref not in aliases and not fact["returned"] and fact["consumers"]:
            duplicates[fingerprint([node["operator"], node["arguments"], values[ref]["dtype"]])].append(key)
        if (
            fact["returned"]
            or ref in aliases
            or len(fact["consumers"]) != 1
            or not (op in MATRIX | REDUCTIONS or node["pointwise"] and op not in COPY)
        ):
            continue
        child = fact["consumers"][0]
        nxt = nodes[child]
        if nxt["random"] or types[child] in COPY or len(nxt["outputs"]) != 1:
            continue
        if nxt["pointwise"] or (op not in MATRIX and types[child] in REDUCTIONS):
            edges[key] = child

    for repeated in duplicates.values():
        if len(repeated) > 1:
            affected = set(repeated[1:])
            yield "reuse", set(repeated), affected, {nodes[k]["outputs"][0] for k in affected}
    # Keep only actual post-ops in an epilogue. Exclude independent branches
    # feeding those ops, and stop before the next reduction.
    post = set()
    for anchor in edges:
        if types[anchor] in MATRIX:
            key = anchor
            post.add(key)
            while key in edges and nodes[edges[key]]["pointwise"]:
                key = edges[key]
                post.add(key)
    chains = defaultdict(set)
    for key, child in edges.items():
        if (key in post) == (child in post):
            chains[key].add(child)
            chains[child].add(key)
    while chains:
        todo = {next(iter(chains))}
        part = set()
        while todo:
            key = todo.pop()
            part.add(key)
            todo.update(chains.pop(key) - part)
        internal = {nodes[k]["outputs"][0] for k in part if edges.get(k) in part}
        anchors = {k for k in part if types[k] in MATRIX}
        if version >= 2 and len(anchors) > 1:
            notes.append("矩阵分支 " + ", ".join(sorted(anchors)) + " 汇合，无法确定唯一后处理锚点，未计融合收益。")
            continue
        if anchors:
            yield "epilogue", part, part - anchors, internal
        elif any(types[k] in REDUCTIONS for k in part):
            yield "reduction", part, part, internal
        else:
            yield "pointwise", part, part, internal


def valid_time(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def validate_activities(events, prefix=""):
    for event in events:
        if (
            not valid_time(event["duration_us"])
            or not valid_time(event["start_us"])
            or type(event["stream"]) is not int
            or event["stream"] < 0
            or (
                event["correlation"] is not None and (type(event["correlation"]) is not int or event["correlation"] < 0)
            )
            or event["kind"] not in ("kernel", "gpu_memcpy", "gpu_memset")
        ):
            raise ValueError(prefix + "invalid GPU activity")


def validate_scope(row, events, limitation, prefix=""):
    ids = row["activity_ids"]
    if ids != sorted(set(ids)) or any(type(i) is not int or not 0 <= i < len(events) for i in ids):
        raise ValueError(prefix + "invalid or duplicate activity reference")
    stats = activity_stats(events, ids, limitation)
    if any(type(row[k]) is not type(v) or row[k] != v for k, v in stats.items()):
        raise ValueError(prefix + "profile totals differ from linked device activities")


def verified_scopes(profile, case, source_lines):
    """Check activity identities and totals before deriving region costs."""
    graph = profile["graph"]
    events = profile["activities"]
    repeats = profile["repeats"]
    if not isinstance(graph, dict):
        raise ValueError("invalid graph evidence")
    complete = "reason" not in graph
    notes = [s for s in (profile["limitation"], graph.get("reason")) if s]
    if not complete and (set(graph) != {"reason"} or not isinstance(graph["reason"], str) or not graph["reason"]):
        raise ValueError("invalid degraded graph")
    if not valid_time(profile["capture_ms"]) or profile["timing"] != "kineto_linked_activity_us":
        raise ValueError("invalid profile timing")
    if type(repeats) is not int or repeats < 1:
        raise ValueError("invalid profiler repeat count")
    rows = {}
    owners = defaultdict(set)
    validate_activities(events)
    if profile["rows"] != sorted(profile["rows"], key=lambda row: -(row["cuda_us"] or 0)):
        raise ValueError("hotspot order differs from observed cost")
    for i, row in enumerate(profile["rows"], 1):
        key = row["node"]
        ids = row["activity_ids"]
        line = row["line"]
        if (
            line is not None
            and (type(line) is not int or not 1 <= line <= len(source_lines))
            or type(row["calls"]) is not int
            or row["calls"] < 1
            or not valid_time(row["cpu_us"])
            or not valid_time(row["cpu_self_us"])
            or not all(valid_dims(shape) for shape in row["shapes"])
            or row["id"] != f"{case['name']}/op-{i}"
            or row["expression"] != (source_lines[line - 1].strip() if line else None)
            or complete
            and (key in rows or row["calls"] != repeats)
        ):
            raise ValueError("invalid dispatch scope")
        validate_scope(row, events, profile["limitation"])
        rows[key] = row
        for j in ids:
            owners[j].add(key)
    if any("ambiguous_scopes" in events[index] for index in owners) or (not events and not profile["limitation"]):
        raise ValueError("inconsistent device activity attribution")
    linked = coverage(events, owners.keys())
    if any(len(keys) > 1 for keys in owners.values()):
        notes.append("shared scope activities counted once, attribution is not exclusive")
    if linked["all"]["unlinked"]:
        notes.append("some activities have no unique observed dispatch")
    if any(row["line"] is None for row in rows.values()):
        notes.append("some dispatches have no source location")
    analysis = {
        "complete": complete,
        "limitations": notes,
        "coverage": linked,
        "opportunities": [],
        "repeats": repeats,
        "profile_sha256": fingerprint(profile),
    }
    return analysis, rows, owners


def analyze(profile, case, candidates, source_lines):
    """Rebuild all derived graph evidence without PyTorch or a model."""
    version = profile.get("graph_version", 1)
    if type(version) is not int or version not in (1, VERSION):
        raise ValueError("unknown profile graph version")
    analysis, rows, owners = verified_scopes(profile, case, source_lines)
    if not analysis["complete"]:
        return analysis
    graph = profile["graph"]
    events = profile["activities"]
    repeats = profile["repeats"]
    device = (
        profile["device"]
        if version >= 2
        else next((meta["device"] for key, meta in graph["values"].items() if key.startswith("i")), None)
    )
    if not isinstance(device, str) or not device.startswith("cuda:") or not device[5:].isdigit():
        raise ValueError("invalid source device")
    nodes, types, facts = dataflow(graph, rows, case["args"], version, device)
    analysis.update(values=facts, operators=dict(Counter(n["operator"] for n in nodes.values())))
    result = analysis["opportunities"]
    total = analysis["coverage"]["all"]["us"]
    complete_evidence = not analysis["limitations"]
    for kind, region, affected, possible in regions(
        nodes, types, graph["values"], facts, version, analysis["limitations"]
    ):
        order = sorted(region, key=lambda key: int(key[1:]))
        ids = {j for k in affected for j in rows[k]["activity_ids"]}
        # Shared work cannot be assigned exclusively to a post-op or a duplicate.
        exclusive = {i for i in ids if owners[i] <= affected}
        cost = activity_stats(events, exclusive, profile["limitation"])
        kernels = cost["kernel_count"]
        reference = [rows[k]["id"] for k in order]
        strategies = [c["id"] for c in candidates if set(reference) <= set(c["evidence"])]
        lines = sorted({nodes[k]["line"] for k in region if nodes[k]["line"] is not None})
        supported = (
            cost["cuda_us"] is not None
            and cost["cuda_us"] > 0
            and all(any(j in exclusive for j in rows[k]["activity_ids"]) for k in affected)
        )
        if kind in ("pointwise", "reduction"):
            supported = supported and kernels >= 2 * repeats
        confidence = "observed" if supported and complete_evidence else "partial" if supported else "structural"
        item = {
            "id": f"{case['name']}/{kind}/" + "-".join(order),
            "kind": kind,
            "nodes": order,
            "lines": lines,
            "evidence": reference,
            "affected": [k for k in order if k in affected],
            "activity_ids": sorted(exclusive),
            "activity_us_per_call": cost["cuda_us"] / repeats if cost["cuda_us"] is not None else None,
            "share": cost["cuda_us"] / total if total and cost["cuda_us"] is not None else None,
            "kernel_calls_per_call": kernels / repeats if kernels is not None else None,
            "kernel_us_per_call": cost["kernel_us"] / repeats if kernels is not None else None,
            "memcpy_count": cost["copy_count"],
            "gpu_span_us": cost["gpu_span_us"],
            "tensor_refs": sorted(possible),
            "logical_bytes": sum(facts[r]["bytes"] for r in possible),
            "benefit": GUIDANCE[kind][0],
            "constraints": GUIDANCE[kind][1],
            "confidence": confidence,
            "strategies": strategies,
        }
        # Hypothesis only: assume one replacement launch for a fused standalone chain.
        item["potential_launch_reduction"] = (
            max(0, kernels / repeats - int(kind in ("pointwise", "reduction"))) if supported else None
        )
        if version >= 2:
            item["potential_bytes"] = item["logical_bytes"]
            if kind == "layout" and any(facts[r]["materialization"]["output_storage"] for r in possible):
                item.update(
                    potential_bytes=0,
                    potential_launch_reduction=None,
                    benefit="尝试由上游直接生成目标布局，不能直接删除输出复制",
                    constraints="保留输出独立存储、别名、连续性和步幅",
                )
            elif kind == "reuse" and any("materialization" in facts[r] for r in possible):
                item.update(
                    benefit="复用相同精度转换的结果，保留首次转换", constraints="保持舍入、目标 dtype 和输出别名"
                )
        if kind == "epilogue":
            main = {j for k in region - affected for j in rows[k]["activity_ids"]}
            anchor = activity_stats(events, main, profile["limitation"])["cuda_us"]
            item["matrix_us_per_call"] = anchor / repeats if anchor is not None else None
        result.append(item)
    result.sort(key=ranking)
    uses = defaultdict(set)
    for item in result:
        for ref in item["nodes"] + item["activity_ids"]:
            uses[ref].add(item["id"])
    by_id = {item["id"]: item for item in result}
    for item in result:
        related = set().union(*(uses[ref] for ref in item["nodes"] + item["activity_ids"]))
        item["overlaps"] = sorted(related - {item["id"]})
        if version >= 2 and item["overlaps"]:
            item["alternatives"] = {
                other: {
                    "activities": sorted(set(item["activity_ids"]).intersection(by_id[other]["activity_ids"])),
                    "tensors": sorted(set(item["tensor_refs"]).intersection(by_id[other]["tensor_refs"])),
                }
                for other in item["overlaps"]
            }
    return analysis


def ranking(item):
    """Rank evidence independently of strategy availability in v2."""
    return (
        ("observed", "partial", "structural").index(item["confidence"]),
        not item["strategies"] if "potential_bytes" not in item else item["potential_bytes"] == 0,
        -(item["share"] or 0),
        item["kind"] in ("reduction", "epilogue"),
        -(item["potential_launch_reduction"] or 0),
        -item.get("potential_bytes", item["logical_bytes"]),
        item["id"],
    )
