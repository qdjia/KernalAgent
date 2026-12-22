"""Graph-guided, single-site edits. No CUDA or source execution during reconstruction."""

import ast
from hashlib import sha256

from kernelagent.benchmarking.pair import fingerprint
from kernelagent.analysis.graph import PURE, references
from kernelagent.optimization.rules import parse_entry, rewrite_source


def ast_id(code):
    return fingerprint(ast.dump(ast.parse(code)))


def target_context(region, scene, graph):
    """One complete boundary or none. Never truncate an operand or a consumer."""
    region_ids = set(region["nodes"])
    nodes = [n for n in graph["nodes"] if n["id"] in region_ids]
    produced = {r for n in nodes for r in n["outputs"]}
    inputs = {r for n in nodes for r in references(n["arguments"])} - produced
    values = {}
    for ref in sorted(inputs | produced):
        fact = scene["values"][ref]
        outside = sorted(set(fact["consumers"]) - region_ids)
        values[ref] = {**graph["values"][ref], "external_consumers": outside, "returns": fact["return_count"]}
        if "materialization" in fact:
            values[ref]["materialization"] = fact["materialization"]
    return {
        **{
            k: region[k]
            for k in (
                "id",
                "kind",
                "lines",
                "evidence",
                "benefit",
                "constraints",
                "confidence",
                "strategies",
                "activity_us_per_call",
                "share",
                "kernel_calls_per_call",
                "potential_bytes",
                "overlaps",
            )
        },
        "inputs": sorted(inputs),
        "outputs": sorted(r for r in produced if values[r]["external_consumers"] or values[r]["returns"]),
        "values": values,
        "nodes": nodes,
        "limitations": scene["limitations"],
    }


BINARY = {ast.Add: "add", ast.Mult: "mul", ast.Sub: "sub", ast.Div: "div", ast.Pow: "pow", ast.MatMult: "mm"}
CASTS = {"float", "half", "bfloat16", "to"}


def bind_expressions(fn, graph):
    """Align straight-line expressions by ATen op, source line and ordered input edges.
    An opaque expression cannot supply a binding to another match.
    """
    bindings = {arg.arg: f"i{i}" for i, arg in enumerate((*fn.args.posonlyargs, *fn.args.args))}
    sites = {}
    nodes = graph["nodes"]
    # Reuse may hoist a pure expression to its enclosing statement. Do not
    # cross opaque Python calls, writes, conditional evaluation or random state.
    if "torch" in bindings or any(n["random"] or len(n["outputs"]) != 1 for n in nodes):
        return {}
    for n in ast.walk(fn):
        if isinstance(n, (ast.NamedExpr, ast.IfExp, ast.BoolOp, ast.Lambda, ast.comprehension)):
            return {}
        if isinstance(n, ast.Call) and (
            not isinstance(n.func, ast.Attribute)
            or n.func.attr.endswith("_")
            or any(k.arg in (None, "out", "inplace") for k in n.keywords)
        ):
            return {}

    def visit(expr):
        if isinstance(expr, ast.Name):
            return bindings.get(expr.id)
        if isinstance(expr, ast.BinOp):
            op = BINARY.get(type(expr.op))
            args = [expr.left, expr.right]
        elif isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute):
            op = expr.func.attr
            if op in CASTS:
                op = "_to_copy"
            if op == "matmul":
                op = "mm"
            base = expr.func.value
            args = list(expr.args)
            if ast.unparse(base) not in ("torch", "torch.nn.functional"):
                args.insert(0, base)
            if any(not isinstance(k.value, (ast.Constant, ast.Name, ast.Attribute)) for k in expr.keywords):
                return None
        else:
            for child in ast.iter_child_nodes(expr):
                if isinstance(child, ast.expr):
                    visit(child)
            return None
        refs = [visit(a) for a in args if not isinstance(a, ast.Constant)]
        if op not in PURE | {"mm"} or not refs or None in refs:
            return None
        for node in nodes:
            if (
                node["id"] not in sites
                and node["line"] == expr.lineno
                and node["operator"].split(".")[1] == op
                and list(references(node["arguments"])) == refs
            ):
                sites[node["id"]] = (expr, stmt)
                return node["outputs"][0]
        return None

    for stmt in fn.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            name = stmt.targets[0].id
            if name in bindings or name == "torch":
                return {}
            bindings[name] = visit(stmt.value)
        elif isinstance(stmt, ast.Return):
            visit(stmt.value)
        else:
            return {}
    return sites


def local_edit(source, fn, context, sites):
    """Splice only the proven spans. AST offsets are UTF-8 byte offsets."""
    nodes = context["nodes"]
    lines = source.encode().splitlines(keepends=True)

    def pos(row, col):
        return sum(map(len, lines[: row - 1])) + col

    def replace(expr, text):
        return (pos(expr.lineno, expr.col_offset), pos(expr.end_lineno, expr.end_col_offset), text)

    if context["kind"] == "reuse":
        if not all(n["id"] in sites for n in nodes):
            return
        (first, stmt), *others = [sites[n["id"]] for n in nodes]
        if any(ast.dump(e) != ast.dump(first) for e, _ in others):
            return
        if isinstance(stmt, ast.Assign) and stmt.value is first:
            name = stmt.targets[0].id
            edits = []
        else:
            names = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)} | {
                a.arg for a in ast.walk(fn) if isinstance(a, ast.arg)
            }
            name = "shared"
            while name in names:
                name += "_"
            start = pos(stmt.lineno, stmt.col_offset)
            prefix = lines[stmt.lineno - 1][: stmt.col_offset]
            sep = "; " if prefix.strip() else "\n" + prefix.decode()
            edits = [(start, start, f"{name} = {ast.get_source_segment(source,first)}{sep}"), replace(first, name)]
        edits.extend(replace(e, name) for e, _ in others)
        strategy = "reuse_cast" if nodes[0]["operator"].startswith("aten._to_copy.") else "reuse_expression"
    elif context["kind"] == "epilogue":
        matrices = [n for n in nodes if n["operator"] == "aten.mm.default"]
        if len(matrices) != 1:
            return
        (mm,) = matrices
        (ref,) = mm["outputs"]
        add = next((n for n in nodes if n["operator"] == "aten.add.Tensor" and ref in references(n["arguments"])), None)
        if not add or not {mm["id"], add["id"]} <= sites.keys():
            return
        product, statement = sites[mm["id"]]
        expr, _ = sites[add["id"]]
        if not isinstance(expr, ast.BinOp) or not isinstance(expr.op, ast.Add):
            return
        operands = [product.left, product.right] if isinstance(product, ast.BinOp) else product.args
        if len(operands) != 2 or not all(isinstance(n, ast.Name) for n in operands):
            return
        refs = list(references(add["arguments"]))
        if len(refs) != 2 or refs.count(ref) != 1:
            return
        i = refs.index(ref)
        term, bias = (expr.left, expr.right) if i == 0 else (expr.right, expr.left)
        if not isinstance(bias, ast.Name):
            return
        values = context["values"]
        a, b = [values[r] for r in references(mm["arguments"])]
        c = values[refs[1 - i]]
        out = values[ref]
        if (
            not all(t["contiguous"] and t["device"] == out["device"] and t["dtype"] == out["dtype"] for t in (a, b, c))
            or out["dtype"] not in ("torch.float16", "torch.float32", "torch.bfloat16")
            or len(a["shape"]) != 2
            or len(b["shape"]) != 2
            or len(c["shape"]) > 2
            or values[add["outputs"][0]]["shape"] != out["shape"]
            or out["returns"]
            or out["external_consumers"]
        ):
            return
        left, right = operands
        replacement = f"{bias.id}.addmm({left.id}, {right.id})"
        if term is product:
            edits = [replace(expr, replacement)]
        elif (
            isinstance(term, ast.Name)
            and isinstance(statement, ast.Assign)
            and statement.value is product
            and statement.targets[0].id == term.id
            and bias.id in {a.arg for a in ast.walk(fn) if isinstance(a, ast.arg)}
            and sum(isinstance(n, ast.Name) and n.id == term.id and isinstance(n.ctx, ast.Load) for n in ast.walk(fn))
            == 1
        ):
            edits = [replace(product, replacement), replace(expr, term.id)]
        else:
            return
        strategy = "addmm"
    else:
        return
    return strategy, sorted(edits, reverse=True)


def apply_edits(source, edits):
    data = source.encode()
    for start, end, text in edits:
        data = data[:start] + text.encode() + data[end:]
    return data.decode()


def generation_catalog(catalog, plan, ranked, visible, source, rewrites):
    """Expand verified opportunities before a single bounded search, offline reproducible."""
    policy = plan["generation"]
    if policy not in ("graph-v1", "rules-v1", "local-v1"):
        raise ValueError("unsupported generation policy")
    catalog["generation"] = policy
    tree, fn = parse_entry(source, plan["entry"])
    profiles = {p["name"]: p for p in visible}
    ordinary_module = all(isinstance(n, (ast.FunctionDef, ast.Import, ast.ImportFrom)) for n in tree.body)
    bindings = {}
    candidates = []
    seen = {ast_id(source)}

    def include(row, code):
        key = ast_id(code)
        if key in seen:
            catalog["rejected"].append({"id": row["id"], "reason": "duplicate AST"})
            return
        seen.add(key)
        row.update(ast_sha256=key, source_sha256=sha256(code.encode()).hexdigest())
        candidates.append(row)

    if policy != "local-v1":
        for row in catalog["eligible"]:
            row.update(origin="existing_rule", hypothesis=row["strategy"], risk=row["applicability"]["contract"])
            include(row, rewrite_source(source, plan["entry"], rewrites[row["id"]]))

    targets = {}
    skipped = {}
    for item in ranked:
        key = item["id"]
        case = key.split("/")[0]
        scene = catalog["analysis"][case]
        graph = profiles[case]["graph"]
        target = None
        # Partial dispatch attribution still tells the planner about dependency
        # and alias constraints. Never upgrade it to measured savings.
        if plan.get("proposal") and len(item["nodes"]) <= 16 and item["lines"]:
            target = target_context(item, scene, graph)
            if len(target["values"]) <= 32:
                targets[key] = target
        if not item["lines"] or item["confidence"] == "structural" or not item["potential_bytes"]:
            skipped[key] = "insufficient attributed work or required storage"
            continue
        if policy == "rules-v1":
            continue
        edit = None
        if ordinary_module and item["kind"] in ("reuse", "epilogue"):
            if case not in bindings:
                bindings[case] = bind_expressions(fn, graph)
            target = target or target_context(item, scene, graph)
            edit = local_edit(source, fn, target, bindings[case])
        if not edit:
            if not item["strategies"]:
                skipped[key] = "no proven local expression binding or native composition"
            continue
        strategy, edits = edit
        code = apply_edits(source, edits)
        try:
            compile(code, "candidate.py", "exec")
        except SyntaxError as exc:
            catalog["rejected"].append({"id": key, "reason": f"invalid statement splice: {exc.msg}"})
            continue
        hot = [r for r in profiles[case]["rows"] if r["id"] in item["evidence"] and r["cuda_us"]]
        evidence = [r["id"] for r in hot]
        row = {
            "id": strategy + "-" + fingerprint([key, edits])[:12],
            "strategy": strategy,
            "origin": "local_generation",
            "lines": [min(item["lines"]), max(item["lines"])],
            "opportunities": [key],
            "evidence": evidence,
            "hypothesis": item["benefit"],
            "risk": item["constraints"],
            "edits": edits,
            "cuda_us_by_case": {case: item["activity_us_per_call"] * scene["repeats"]},
            "top_hotspots": [{k: r[k] for k in ("id", "operator", "line", "cuda_us")} for r in hot[:3]],
        }
        if plan.get("search"):
            row["direct_inputs"] = all(ref.startswith("i") for ref in target["inputs"])
        include(row, code)

    order = {region["id"]: i for i, region in enumerate(ranked)}
    candidates.sort(key=lambda c: order[c["opportunities"][0]] if c["opportunities"] else len(order))
    catalog["mixed"] = bool(candidates and plan.get("proposal"))
    if plan.get("proposal"):
        # Reserve a turn even with eligible rules. Prefer a different region.
        covered = {key for row in candidates for key in row["opportunities"]}
        keys = sorted(targets, key=lambda key: (targets[key]["confidence"] == "structural", key in covered))
        limit = plan["limits"]["max_candidates"]
        slots = min(2, max(1, limit - len(candidates)))
        for i in range(slots):
            key = keys[i % len(keys)] if keys else None
            row = {
                "id": f"proposal-{i+1}",
                "strategy": "model",
                "origin": "model_generation",
                "opportunities": [key] if key else [],
            }
            candidates.insert(1 + i * 2 if limit > 1 and candidates else 0, row)
    catalog["targets"] = {
        k: targets[k] for row in candidates if row["origin"] == "model_generation" for k in row["opportunities"]
    }
    catalog.update(eligible=candidates, skipped=skipped, selected=candidates[0]["id"] if candidates else None)
    if candidates:
        catalog["reason"] = (
            "ranked visible regions with a reserved turn for authorized proposals"
            if plan.get("proposal")
            else "ranked visible regions"
        )
    elif ranked:
        catalog["reason"] = "no applicable implementation for measured opportunities"
    return catalog
