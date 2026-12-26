"""Lower one complete visible Graph V2 to a bounded pointwise or row program. No GPU imports."""

import ast
import hashlib
import math
import re

from kernelagent.benchmarking.pair import fingerprint
from kernelagent.optimization import reduction
from kernelagent.optimization.rules import parse_entry

CONFIG = dict(backend="triton", generator=1, block=256, enable_fp_fusion=False,
              precision="fp32 arithmetic, round at every ATen half result")
CURRENT = dict(CONFIG, generator=2)
SCHEDULED = dict(CURRENT, generator=3)
BLOCKS = (128, 256, 512)
TYPES = {"torch.float16": "float16", "torch.float32": "float32"}
BINARY = {"add": "+", "sub": "-", "mul": "*", "div": "/"}
UNARY = {"neg", "abs", "relu", "sigmoid", "exp", "silu", "_to_copy"}


def lower(source, entry, graph, *, config=CURRENT):
    """Reject shape-dependent constants and control flow even if one trace looks straight-line."""
    _, fn = parse_entry(source, entry)
    names = [a.arg for a in (*fn.args.posonlyargs, *fn.args.args)]
    legacy_collision = config["generator"] == 1 and (
        "_launch" in names or entry in {"torch", "triton", "tl", "libdevice", "_launch", "_prepare"})
    if (legacy_collision or fn.args.defaults or fn.args.posonlyargs or len(names) != len(graph["inputs"])
            or any(isinstance(n, (ast.If, ast.IfExp, ast.For, ast.While, ast.BoolOp, ast.Compare, ast.Subscript,
                                  ast.comprehension, ast.Try, ast.With, ast.Match, ast.NamedExpr, ast.Lambda))
                   for n in ast.walk(fn))):
        raise ValueError("only a straight-line tensor entry with explicit arguments is supported")
    row = config in (reduction.LEGACY, reduction.SINGLE, reduction.CONFIG)
    extra = reduction.UNARY | {"mean", "sum", "square", "pow", "dtype"} if row else set()
    if config == reduction.CONFIG:
        extra.add("amax")
    locals_ = set(names) | {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    for node in ast.walk(fn):
        if isinstance(node, ast.Name) and node.id not in locals_ | {"torch", "F"}:
            raise ValueError(f"external dependency at line {node.lineno}")
        if isinstance(node, ast.stmt) and not isinstance(node, (ast.FunctionDef, ast.Assign, ast.Return, ast.Expr)):
            raise ValueError(f"unresolved statement at line {node.lineno}")
        if isinstance(node, ast.Attribute) and node.attr not in UNARY | extra | BINARY.keys() | {
                "float", "half", "to", "float16", "float32", "nn", "functional"}:
            raise ValueError(f"unsupported attribute at line {node.lineno}: {node.attr}")
        if isinstance(node, ast.keyword) and node.arg in (None, "out", "inplace"):
            raise ValueError("output mutation or dynamic keywords")
        if isinstance(node, ast.Call) and not isinstance(node.func, ast.Attribute):
            raise ValueError(f"unresolved call at line {node.lineno}")
    values = graph["values"]
    inputs = [f"i{i}" for i in range(len(names))]
    if not inputs or graph["inputs"] != [{"ref": key} for key in inputs]:
        raise ValueError("tensor parameters only; scalar literals are supported")
    first = values["i0"]
    if not 0 < math.prod(first["shape"]) < 2**31:
        raise ValueError("requires a nonempty, int32-indexable tensor")
    for key, meta in values.items():
        if not row and meta["shape"] != first["shape"]:
            raise ValueError(f"{key}: broadcasting or shape change")
        if not meta["contiguous"] or meta["storage"] != key:
            raise ValueError(f"{key}: non-contiguous or shared storage")
        if meta["device"] != first["device"] or not first["device"].startswith("cuda"):
            raise ValueError("all operands must be on the same CUDA device")
        if meta["dtype"] not in TYPES:
            raise ValueError(f"{key}: unsupported dtype")
    refs = {key: i for i, key in enumerate(inputs)}
    steps = []
    for node in graph["nodes"]:
        namespace, _, signature = node["operator"].partition(".")
        op, _, overload = signature.partition(".")
        args, keywords = node["arguments"]
        kwargs = dict(keywords["dict"])
        if node["random"] or len(node["outputs"]) != 1:
            raise ValueError(f"{node['id']}: unsupported {node['operator']}")
        out, = node["outputs"]
        dtype = values[out]["dtype"]
        if row and (op in ("pow", "mean", "sum") or op == "amax" and config == reduction.CONFIG):
            op, args = reduction.normalize(node, args, kwargs, dtype)
        elif namespace != "aten" or overload not in {"Tensor", "Scalar", "default"}:
            raise ValueError(f"unsupported overload: {node['operator']}")
        elif (op not in UNARY and op not in BINARY and not (row and op in reduction.UNARY)
              or len(args) != (2 if op in BINARY else 1)):
            raise ValueError(f"{node['id']}: unsupported {node['operator']}")
        elif kwargs != ({"dtype": dtype} if op == "_to_copy" else {}):
            raise ValueError(f"{node['id']}: non-default argument semantics")
        operands = []
        for x in args:
            if isinstance(x, dict) and x.get("ref") in refs:
                operands.append(f"v{refs[x['ref']]}")
            elif type(x) in (int, float) and math.isfinite(x) and abs(x) <= 2**24:
                operands.append(float(x))
            else:
                raise ValueError(f"{node['id']}: nonlocal or unsupported operand")
        steps.append([op, operands, TYPES[dtype]])
        refs[out] = len(refs)
    if len(steps) < 2 or graph["returns"] != {"ref": graph["nodes"][-1]["outputs"][0]}:
        raise ValueError("requires a chain ending in one fresh tensor")
    layout = reduction.layout(graph, inputs, steps, config) if row else {}
    return dict(entry=entry, arguments=names, dtypes=[TYPES[values[k]["dtype"]] for k in inputs],
                steps=steps, config=config, **layout)


def expression(op, operands, reduction_dtype=None):
    x, *rest = map(str, operands)
    if op == "amax":
        return f'tl.max(tl.where(mask, {x}, -float("inf")), axis=0)'
    if op in ("sum", "mean"):
        # dtype= casts each element before FP32 accumulation. The result
        # still rounds separately, like any other half-valued ATen node.
        if reduction_dtype == "float16":
            x = f"{x}.to(tl.float16).to(tl.float32)"
        total = f"tl.sum(tl.where(mask, {x}, 0.0), axis=0)"
        return total if op == "sum" else f"tl.div_rn({total}, width * 1.0)"
    if op == "div":
        return f"tl.div_rn({x}, {rest[0]})"
    if op in BINARY:
        return f"{x} {BINARY[op]} {rest[0]}"
    sigmoid = f"tl.div_rn(1.0, 1.0 + libdevice.exp(-{x}))"
    return {"neg": f"-{x}", "abs": f"tl.abs({x})", "relu": f"tl.where({x} < 0.0, 0.0, {x})",
            "exp": f"libdevice.exp({x})", "sigmoid": sigmoid, "silu": f"{x} * {sigmoid}",
            "sqrt": f"tl.sqrt_rn({x})", "rsqrt": f"tl.rsqrt({x})",
            "reciprocal": f"tl.div_rn(1.0, {x})", "_to_copy": x}[op]


def program_key(plan):
    key = fingerprint(plan)[:16]
    if "anchor" in plan:
        return key + f"_r{plan['anchor']}"
    if plan["config"]["generator"] >= 3:
        block = plan["config"]["block"]
        if type(block) is not int or block not in BLOCKS:
            raise ValueError("unsupported Triton block")
        key += f"_b{block}"
    return key


def emit(plan):
    """Only identifiers from the parsed signature and validated DAG operands enter the source."""
    count = len(plan["arguments"])
    block = plan["config"]["block"]
    pointers = ", ".join(f"p{i}" for i in range(count))
    params = ", ".join(plan["arguments"])
    types = ", ".join(f"torch.{d}" for d in plan["dtypes"])
    symbol = "_ka_" + program_key(plan)
    body = []
    for i, scope in enumerate(plan.get("scopes", ["element"] * count)[:count]):
        load = {"element": "idx, mask, other=0.", "row": "row",
                "feature": "col, mask, other=0.", "feature2": "col, mask, other=0."}[scope]
        body.append(f"    v{i} = tl.load(p{i} + {load}).to(tl.float32)")
    casts = {r["output"]: r["cast"] for r in plan.get("reductions", ())}
    for i, (op, operands, dtype) in enumerate(plan["steps"], count):
        value = expression(op, operands, casts.get(i, plan.get("reduction_dtype")))
        if dtype == "float16":
            value = f"({value}).to(tl.float16).to(tl.float32)"
        body.append(f"    v{i} = {value}")
    if "anchor" in plan and plan["scopes"][-1] == "row":
        body.append(f"    tl.store(out + row, v{i})")
    else:
        body.append(f"    tl.store(out + idx, v{i}, mask)")
    operations = "\n".join(body)
    entry = plan["entry"]
    if entry == symbol:
        raise ValueError("entry conflicts with its kernel symbol")
    if "anchor" in plan:
        body = reduction.body(plan, symbol, pointers, types, operations)
    else:
        body = f'''

@triton.jit
def {symbol}({pointers}, out, n, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n
{operations}


def _prepare(*xs):
    base = xs[0]
    n = base.numel()
    if not base.is_cuda or not 0 < n < 2**31 or any(
        x.device != base.device or x.shape != base.shape or x.dtype != dt or not x.is_contiguous()
        for x, dt in zip(xs, ({types},), strict=True)
    ):
        raise ValueError("expected equal-shape contiguous CUDA inputs with the captured dtypes")
    return torch.empty(base.shape, device=base.device, dtype=torch.{dtype}), n, (triton.cdiv(n, {block}),)


def _launch(*xs):
    out, n, grid = _prepare(*xs)
    with torch.cuda.device(out.device):
        {symbol}[grid](*xs, out, n, {block}, enable_fp_fusion=False)
    return out
'''
    # Only rename our own identifiers, before inserting the user signature.
    imports = {"torch": "import torch", "triton": "import triton", "tl": "import triton.language",
               "libdevice": "from triton.language.extra.cuda import libdevice"}
    aliases = {}
    if plan["config"]["generator"] >= 2:
        for name in ("any", "zip", "ValueError"):
            if name == entry:
                imports[name] = f"from builtins import {name}"
        for name in (*imports, "_prepare", "_launch"):
            private = name
            while private == entry or (name == "_launch" and private in plan["arguments"]):
                private += "_"
            aliases[name] = private
        body = re.sub(r"\b\w+\b", lambda match: aliases.get(match[0], match[0]), body)
    header = []
    for name, statement in imports.items():
        alias = aliases.get(name, name)
        header.append(statement + (f" as {alias}" if name == "tl" or alias != name else ""))
    launch = aliases.get("_launch", "_launch")
    return "\n".join(header) + "\n" + body + f"\n\ndef {entry}({params}):\n    return {launch}({params})\n"


def fusion_candidate(source, plan, visible, original):
    version = plan["compiler"]["version"]
    graph = visible[0]["graph"]
    if version >= 11 and any(n["operator"] in reduction.REDUCTIONS and
                             (version >= 13 or n["operator"] != "aten.amax.default") for n in graph["nodes"]):
        config = reduction.config_for(version)
    else:
        config = SCHEDULED if version >= 7 else CURRENT if version >= 6 else CONFIG
    program = lower(source, plan["entry"], graph, config=config)
    if version >= 7:
        original = dict(original, elements=math.prod(graph["values"][f"i{program.get('anchor', 0)}"]["shape"]))
    if version == 7:  # Archived contract 12 included descriptive fields in the catalog hash.
        original["test"] = dict(intermediates=len(program["steps"])-1, target_kernels=1,
                                require="correct dispatch, stable paired full-entry gain beyond A/A and amortization",
                                max_pairs=plan["limits"]["pairs_per_candidate"], compile_plans=1)
    return configured(original, program)


def configured(original, program):
    digest = hashlib.sha256(emit(program).encode()).hexdigest()
    return dict(original, id="triton-" + program_key(program), origin="graph_generation",
                implementation="triton", strategy="row_fusion" if "anchor" in program else "pointwise_fusion",
                program=program,
                source_sha256=digest, direct_inputs=False,
                hypothesis="Fuse the visible chain into one launch without intermediate tensor stores",
                risk=("Preserve broadcast, cast boundaries and output layout; verify FP32 reduction order"
                      if "anchor" in program else
                      "Preserve each cast, output layout, pointwise rounding and independent storage"))


def revise(parent, block):
    program = parent["program"]
    if "anchor" in program:
        raise ValueError("row blocks are bound to the runtime width")
    if block == program["config"]["block"]:
        raise ValueError("duplicate kernel configuration")
    revised = configured(parent, dict(program, config=dict(program["config"], block=block)))
    return dict(revised, parent=parent["id"], strategy="change_block",
                hypothesis="Change program count at fixed arithmetic; require a stable direct paired gain")
