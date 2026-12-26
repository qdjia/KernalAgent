"""One complete row per program. No compiler imports during evidence replay."""
import math

MAX_WIDTH = 4096
WARPS = 4
LEGACY = dict(backend="triton", generator=4, enable_fp_fusion=False, num_warps=WARPS,
              block="next_power_of_two(width)", max_width=MAX_WIDTH,
              precision="fp32 arithmetic and reduction, round at every ATen half result")
SINGLE = dict(LEGACY, generator=5,
              precision="cast to reduction dtype before FP32 accumulation; round every ATen half result")
CONFIG = dict(SINGLE, generator=6, stages=2)
REDUCTIONS = {"aten.amax.default": "amax", "aten.mean.dim": "mean", "aten.sum.dim_IntList": "sum"}
UNARY = {"rsqrt", "sqrt", "reciprocal"}


def config_for(policy_version):
    return CONFIG if policy_version >= 13 else SINGLE if policy_version == 12 else LEGACY


def block_for(width):
    return 1 << (width - 1).bit_length()


def schedule(shape):
    if len(shape) != 2 or not (0 < shape[1] <= MAX_WIDTH and shape[0] > 0 and math.prod(shape) < 2**31):
        raise ValueError(f"expected [rows, width] with 1..{MAX_WIDTH} columns and int32 indexing")
    rows, width = shape
    return dict(grid=rows, width=width, block=block_for(width), num_warps=WARPS)


def normalize(node, args, kwargs, dtype):
    op = node["operator"]
    if op in REDUCTIONS:
        if (len(args) != 3 or args[1] not in ({"list": [-1]}, {"list": [1]}) or args[2] is not True
                or kwargs not in ({}, {"dtype": dtype})):
            raise ValueError(f"expected last-axis {'amax' if REDUCTIONS[op] == 'amax' else 'sum/mean'} with keepdim=True")
        return REDUCTIONS[op], args[:1]
    if op == "aten.pow.Tensor_Scalar" and args[1:] == [2] and not kwargs:
        return "mul", [args[0], args[0]]
    raise ValueError(f"unsupported overload: {op}")


def shapes_for(shape):
    rows, width = shape
    return {"element": shape, "feature": [width], "feature2": [1, width], "row": [rows, 1]}


def layout(graph, inputs, steps, config):
    values = graph["values"]
    # A full input must anchor both dimensions. Never infer an outer product.
    matrices = [i for i, key in enumerate(inputs) if len(values[key]["shape"]) == 2]
    if not matrices:
        raise ValueError("row fusion requires a matrix input")
    anchor = max(matrices, key=lambda i: math.prod(values[inputs[i]]["shape"]))
    shape = values[inputs[anchor]]["shape"]
    launch = schedule(shape)
    shapes = shapes_for(shape)
    # A singleton axis can make two input roles indistinguishable. Pin that
    # axis when specializing instead of guessing how the second matrix scales.
    fixed = [i for i, n in enumerate(shape) if n == 1 and len(matrices) > 1]
    scopes = []
    for key in inputs:
        scope = next((s for s, size in shapes.items() if values[key]["shape"] == size), None)
        if not scope:
            raise ValueError(f"{key}: unsupported row/feature broadcast")
        scopes.append(scope)
    reduced = set()
    stages = []
    for node, (op, operands, dtype) in zip(graph["nodes"], steps, strict=True):
        refs = [int(x[1:]) for x in operands if isinstance(x, str)]
        kinds = {scopes[i] for i in refs}
        if op in REDUCTIONS.values():
            if kinds != {"element"} or len(stages) >= config.get("stages", 1) or (stages and refs[0] not in reduced):
                if config != CONFIG:
                    raise ValueError("requires one reduction on a full matrix")
                raise ValueError("requires one reduction or two dependent reductions on full rows")
            reduction_dtype = dtype if node["arguments"][1]["dict"] else None
            stages.append(dict(output=len(scopes), operand=refs[0], op=op, cast=reduction_dtype,
                               identity="-inf" if op == "amax" else "zero"))
            # From here on the returned value must depend on the latest stage.
            reduced = {len(scopes)}
            scope = "row"
        else:
            if reduced.intersection(refs):
                reduced.add(len(scopes))
            if "element" in kinds or ("row" in kinds and len(kinds) > 1):
                scope = "element"
            elif "feature2" in kinds:
                scope = "feature2"
            else:
                scope, = kinds
        if values[node["outputs"][0]]["shape"] != shapes[scope]:
            raise ValueError(f"{node['id']}: inconsistent broadcast")
        scopes.append(scope)
    if len(scopes) - 1 not in reduced:
        raise ValueError("requires a fresh output depending on the reduction")
    result = dict(anchor=anchor, axis=1, scopes=scopes, visible=launch)
    if config == CONFIG:
        result.update(reductions=stages, fixed_axes=fixed)
    elif config == SINGLE:
        result.update(reduction_dtype=reduction_dtype, fixed_axes=fixed)
    return result


def verify_specializations(program, settings, checks):
    """Only inspect scenarios with recorded launches, after search has been replayed."""
    blocks = {}
    for case in (*settings["scenarios"], settings["final"]):
        info = checks.get(case["name"], {}).get("execution", {})
        if "binary" not in info:
            continue
        args = case["args"]
        base = args[program["anchor"]]["shape"]
        if any(base[i] != 1 for i in program.get("fixed_axes", ())):
            raise ValueError("ambiguous singleton broadcast specialization")
        shapes = shapes_for(base)
        for i, (arg, dtype) in enumerate(zip(args, program["dtypes"], strict=True)):
            shape = shapes[program["scopes"][i]]
            if (arg.get("shape") != shape or arg["dtype"] != dtype
                    or arg.get("layout") == "strided" and math.prod(shape) > 1):
                raise ValueError("launched specialization violates captured input roles")
        if blocks.setdefault(info["binary"], info["block"]) != info["block"]:
            raise ValueError("one Triton binary cannot encode distinct constexpr blocks")


def body(plan, symbol, pointers, types, operations):
    anchor = plan["anchor"]
    sizes = {"element": "base.shape", "feature": "(width,)", "feature2": "(1, width)", "row": "(rows, 1)"}
    shapes = ", ".join(sizes[s] for s in plan["scopes"][:len(plan["arguments"])])
    output = "(rows, 1)" if plan["scopes"][-1] == "row" else "base.shape"
    guard = "".join(f" or base.shape[{i}] != 1" for i in plan.get("fixed_axes", ()))
    return f'''

@triton.jit
def {symbol}({pointers}, out, width, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    mask = col < width
    idx = row * width + col
{operations}


def _prepare(*xs):
    base = xs[{anchor}]
    if not base.is_cuda or base.ndim != 2 or not 0 < base.numel() < 2**31 or base.shape[1] > {MAX_WIDTH}{guard}:
        raise ValueError("unsupported row dimensions")
    rows, width = base.shape
    if any(x.device != base.device or x.shape != shape or x.dtype != dt or not x.is_contiguous()
           for x, shape, dt in zip(xs, ({shapes},), ({types},), strict=True)):
        raise ValueError("expected captured contiguous row and feature input roles and dtypes")
    return torch.empty({output}, device=base.device, dtype=torch.{plan["steps"][-1][2]}), width, (rows,)


def _launch(*xs):
    out, width, grid = _prepare(*xs)
    with torch.cuda.device(out.device):
        {symbol}[grid](*xs, out, width, triton.next_power_of_2(width), num_warps={WARPS}, enable_fp_fusion=False)
    return out
'''
