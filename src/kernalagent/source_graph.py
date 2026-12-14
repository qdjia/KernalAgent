"""Observed eager dataflow and deterministic, offline source opportunity analysis."""

import math
from collections import Counter, defaultdict

from .activity import activity_stats
from .pair import fingerprint

VERSION = 1


class Invocation:
    """One eager call. Weak identity for live Tensor objects, weak storage handles for views."""

    def __init__(self, inputs):
        from torch.utils.weak import WeakIdKeyDictionary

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
            raise ValueError(f"unsupported argument {type(value).__name__}")
        if name is None:
            ref = self.refs.get(value)
            if ref is None:
                raise ValueError("tensor producer outside the observed entry")
            return {"ref": ref}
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

    def operation(self, func, line, args, kwargs, output):
        import torch
        from torch.utils._pytree import tree_leaves, tree_map

        if func._schema.is_mutable:
            raise ValueError(f"mutable operation {func} at line {line}, alias versions unknown")
        key = f"n{len(self.nodes) + 1}"
        arguments = tree_map(lambda x: self.record(x, None), [list(args), kwargs])
        outputs = []
        for i, t in enumerate(tree_leaves(output)):
            if not isinstance(t, torch.Tensor):
                raise ValueError(f"scalar extracted by {func} at line {line}, dataflow unknown")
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
        from torch.utils._pytree import tree_map

        return {
            "inputs": self.inputs,
            "nodes": self.nodes,
            "values": self.values,
            "returns": tree_map(lambda x: self.record(x, None), result),
        }


def references(tree):
    if isinstance(tree, dict):
        if set(tree) == {"ref"}:
            yield tree["ref"]
        else:
            yield from references(list(tree.values()))
    elif isinstance(tree, (list, tuple)):
        for item in tree:
            yield from references(item)


def dataflow(graph, rows, arguments):
    """Validate topological order. Tensor consumers count operations, not argument occurrences."""
    values = graph["values"]
    consumers = defaultdict(set)
    seen = set()
    for i, (item, arg) in enumerate(zip(graph["inputs"], arguments, strict=True)):
        if "scalar" in arg:
            if item != arg["scalar"]:
                raise ValueError("graph scalar differs from input")
            continue
        key = f"i{i}"
        meta = values[key]
        if (
            item != {"ref": key}
            or meta["shape"] != arg["shape"]
            or meta["dtype"] != "torch." + arg["dtype"]
            or ("stride" in arg and meta["stride"] != arg["stride"])
        ):
            raise ValueError("graph tensor differs from input")
        seen.add(key)
    nodes = {}
    for index, node in enumerate(graph["nodes"], 1):
        key = node["id"]
        row = rows[key]
        if key != f"n{index}" or node["operator"] != row["operator"] or node["line"] != row["line"]:
            raise ValueError("dispatch identity differs from graph")
        nodes[key] = node
        for ref in references(node["arguments"]):
            if ref not in seen:
                raise ValueError("missing or forward tensor reference")
            consumers[ref].add(key)
        for j, ref in enumerate(node["outputs"]):
            if ref != f"{key}.{j}":
                raise ValueError("invalid tensor output identity")
            seen.add(ref)
            if values[ref]["storage"] not in seen:
                raise ValueError("invalid storage reference")
    returned = set(references(graph["returns"]))
    if seen != values.keys() or not returned <= seen or rows.keys() != nodes.keys():
        raise ValueError("graph and profile references differ")
    facts = {}
    for ref, meta in values.items():
        owner = meta["storage"]
        if owner not in values or values[owner]["storage"] != owner or len(meta["shape"]) != len(meta["stride"]):
            raise ValueError("invalid tensor metadata")
        facts[ref] = {
            "bytes": math.prod(meta["shape"]) * meta["element_bytes"],
            "consumers": sorted(consumers[ref]),
            "returned": ref in returned,
            "alias": owner != ref,
            "input_storage": owner.startswith("i"),
        }
    return nodes, facts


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


def regions(nodes, values, facts):
    """Yield (kind, participating ops, cost-bearing ops, possibly avoidable materializations)."""
    types = {
        k: node["operator"].split(".")[1] if node["operator"].startswith("aten.") else None for k, node in nodes.items()
    }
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
        if anchors:
            yield "epilogue", part, part - anchors, internal
        elif any(types[k] in REDUCTIONS for k in part):
            yield "reduction", part, part, internal
        else:
            yield "pointwise", part, part, internal


def verified_scopes(profile, case, source_lines):
    """Check activity identities and totals before deriving region costs."""
    graph = profile["graph"]
    events = profile["activities"]
    repeats = profile["repeats"]
    complete = "reason" not in graph
    notes = [s for s in (profile["limitation"], graph.get("reason")) if s]
    if type(repeats) is not int or repeats < 1:
        raise ValueError("invalid profiler repeat count")
    rows = {}
    owners = defaultdict(set)
    for event in events:
        if (
            event["duration_us"] < 0
            or not math.isfinite(event["duration_us"])
            or event["kind"] not in ("kernel", "gpu_memcpy", "gpu_memset")
        ):
            raise ValueError("invalid GPU activity")
    if profile["rows"] != sorted(profile["rows"], key=lambda row: -(row["cuda_us"] or 0)):
        raise ValueError("hotspot order differs from observed cost")
    for i, row in enumerate(profile["rows"], 1):
        key = row["node"]
        ids = row["activity_ids"]
        line = row["line"]
        if (
            line is not None
            and not 1 <= line <= len(source_lines)
            or row["id"] != f"{case['name']}/op-{i}"
            or row["expression"] != (source_lines[line - 1].strip() if line else None)
            or complete
            and (key in rows or row["calls"] != repeats)
            or ids != sorted(set(ids))
            or any(type(j) != int or not 0 <= j < len(events) for j in ids)
        ):
            raise ValueError("invalid dispatch scope or duplicate activity reference")
        stats = activity_stats(events, ids, profile["limitation"])
        if any(row[field] != value for field, value in stats.items()):
            raise ValueError("profile totals differ from linked device activities")
        rows[key] = row
        for j in ids:
            owners[j].add(key)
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
    analysis, rows, owners = verified_scopes(profile, case, source_lines)
    if not analysis["complete"]:
        return analysis
    graph = profile["graph"]
    events = profile["activities"]
    repeats = profile["repeats"]
    nodes, facts = dataflow(graph, rows, case["args"])
    analysis.update(values=facts, operators=dict(Counter(n["operator"] for n in nodes.values())))
    result = analysis["opportunities"]
    total = analysis["coverage"]["all"]["us"]
    for kind, region, affected, possible in regions(nodes, graph["values"], facts):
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
        confidence = (
            "observed" if supported and not analysis["limitations"] else "partial" if supported else "structural"
        )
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
    for item in result:
        related = set().union(*(uses[ref] for ref in item["nodes"] + item["activity_ids"]))
        item["overlaps"] = sorted(related - {item["id"]})
    return analysis


def ranking(item):
    """Evidence first, then availability, affected share, risk and possible work saved."""
    return (
        ("observed", "partial", "structural").index(item["confidence"]),
        not item["strategies"],
        -(item["share"] or 0),
        item["kind"] in ("reduction", "epilogue"),
        -(item["potential_launch_reduction"] or 0),
        -item["logical_bytes"],
        item["id"],
    )


def graph_report(summary, profiles):
    """One presentation contract for the CLI, Markdown and the workbench."""
    analysis = summary["selection"].get("analysis", {})
    trials = {t["candidate_id"]: t for t in summary["attempts"]}
    report = {}
    for profile in profiles:
        name = profile["name"]
        if name not in analysis:
            continue
        scene = analysis[name]
        graph = profile["graph"]
        repeats = scene["repeats"]
        totals = scene["coverage"]["all"]
        ratio = totals["time_fraction"]
        fraction = "未知" if ratio is None else f"{ratio:.1%}"
        status = "完整" if scene["complete"] else "降级"
        operators = (
            Counter(scene["operators"]) if scene["complete"] else Counter(row["operator"] for row in profile["rows"])
        )
        top = ", ".join(op for op, _ in operators.most_common(3))
        title = (
            f"{name} · {status} · {len(graph.get('nodes', []))} 个操作 · GPU 活动关联 "
            f"{totals['linked']}/{totals['count']} · 时间覆盖 {fraction} · {repeats} 次追踪 · {top}"
        )
        hot = []
        for row in profile["rows"]:
            hot.append(
                {
                    **{
                        key: row[key]
                        for key in (
                            "node",
                            "line",
                            "operator",
                            "expression",
                            "activity_ids",
                            "shapes",
                            "calls",
                            "gpu_span_us",
                        )
                    },
                    "activity_us": row["cuda_us"] / repeats if row["cuda_us"] is not None else None,
                    "kernel_us": row["kernel_us"] / repeats if row["kernel_us"] is not None else None,
                    "kernels": row["kernel_count"] / repeats if row["kernel_count"] is not None else None,
                    "cpu_scope_us": row["cpu_us"] / repeats,
                    "evidence": row["id"],
                }
            )
        # One strategy may cover several overlapping regions. Its benchmark
        # measured the full entry and is referenced once, never split across regions.
        checks = {}
        for key, trial in trials.items():
            if name in trial["correctness"]:
                checks[key] = {
                    "correct": trial["correctness"][name]["passed"],
                    "verdict": trial["measurements"].get(name, {}).get("verdict"),
                    "outcome": trial["outcome"],
                    "evidence": trial["folder"] + "/attempt.json",
                }
        items = []
        for rank, item in enumerate(scene["opportunities"], 1):
            status = {key: trials[key]["outcome"] if key in trials else "untried" for key in item["strategies"]}
            items.append(
                {
                    **item,
                    "rank": rank,
                    "trial_outcomes": status,
                    "recommended": summary["selected"] in status,
                    "implementation": "linked" if status else "no_eligible_rewrite",
                }
            )
        report[name] = {
            **scene,
            "title": title,
            "ranking_basis": "证据完整性、已有策略、受影响活动占比、数值风险、理论可减少提交、逻辑字节、稳定 ID",
            "entry_checks": checks,
            "hotspots": hot,
            "opportunities": items,
            "graph": graph,
            "activities": profile["activities"],
            "graph_version": VERSION,
            "capture_ms": profile["capture_ms"],
        }
    return report


def graph_lines(report):
    for scene in report.values():
        yield scene["title"]
        yield scene["ranking_basis"]
        yield from scene["limitations"]
        for row in scene["hotspots"][:3]:
            if row["activity_us"] is not None and row["activity_us"] > 0:
                yield f"- {row['node']} L{row['line']} {row['operator']} · {row['activity_us']:.3f} µs/次 · {row['evidence']}"
        if not scene["opportunities"]:
            yield "当前证据未定位到可支持的优化区域。"
        for item in scene["opportunities"][:5]:
            cost = item["activity_us_per_call"]
            label = "未知" if cost is None else f"{cost:.3f} µs/次"
            if item.get("matrix_us_per_call") is not None:
                label += f"（另计矩阵 {item['matrix_us_per_call']:.3f} µs/次）"
            strategies = ", ".join(f"{k} ({v})" for k, v in item["trial_outcomes"].items()) or "无适用规则"
            yield (
                f"- {item['rank']}. {item['id']} · L{item['lines']} · {item['confidence']} · {label} · "
                f"{item['benefit']} · {item['constraints']} · {strategies}"
            )
