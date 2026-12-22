"""Static, non-executing inference for straight-line tensor functions."""

import ast
import math
import operator
from itertools import islice, zip_longest

from kernalagent.optimization.rules import parse_entry
from kernalagent.runtime.inputs import DTYPES

CAP = 256 << 20
ROLES = ("visible", "selection", "final")
AUTO_SCHEDULE = {"rounds": 3, "scenarios": [{"name": name} for name in ROLES[:2]]}
UNARY = set(
    "float half bfloat16 to type_as contiguous clone detach exp sigmoid tanh relu abs square sqrt rsqrt log log1p clamp pow softmax log_softmax silu gelu sin cos neg bool long".split()
)
REDUCE = {"sum", "mean", "amax", "amin", "norm", "vector_norm"}


def functions(tree):
    definitions = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in definitions:
                raise ValueError(f"L{node.lineno}: duplicate definition of {node.name}")
            definitions[node.name] = node
    return definitions


def entries(source):
    tree = ast.parse(source)
    defs = functions(tree)
    internal, examples, candidates = set(), set(), {}
    for node in tree.body:
        local = isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        for call in ast.walk(node):
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Name):
                (internal if local else examples).add(call.func.id)
    for name, fn in defs.items():
        if (
            isinstance(fn, ast.FunctionDef)
            and (fn.args.args or fn.args.posonlyargs)
            and any(isinstance(x, ast.Return) and x.value is not None for x in fn.body)
        ):
            candidates[name] = f"{name}({ast.unparse(fn.args)})"
    roots = candidates.keys() - internal
    preferred = examples & candidates.keys()
    return {key: candidates[key] for key in sorted(preferred or roots or candidates)}


def resolve(source, entry=None):
    if not entry:
        options = entries(source)
        if len(options) != 1:
            raise ValueError(
                "choose --entry from " + ", ".join(options.values())
                if options
                else "no synchronous top-level tensor function returning a value"
            )
        entry = next(iter(options))
    return parse_entry(source, entry)[1]


class Shape(tuple):
    """Axes are positive sizes or negative references. Type keys identify inputs or explicit casts."""

    def __new__(cls, axes, type_key=None):
        shape = super().__new__(cls, axes)
        shape.type_key = type_key
        return shape

    def layout(self, axes):
        return Shape(axes, self.type_key)


CASTS = {"float": "float32", "half": "float16", "bfloat16": "bfloat16", "bool": "bool", "long": "int64"}


def operation(node, aliases, imported):
    args = list(node.args)
    if isinstance(node.func, ast.Attribute):
        base = node.func.value
        while isinstance(base, ast.Attribute):
            base = base.value
        if not isinstance(base, ast.Name) or base.id not in aliases:
            args.insert(0, node.func.value)
    kind = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
    return imported.get(kind, kind), args


def rank_hints(fn, names, aliases, imported):
    hints, minimum, required = {}, {}, {}
    # Rank hints precede dimension propagation so .transpose and reductions see valid axes.
    for node in ast.walk(fn):
        if isinstance(node, ast.Call):
            kind, args = operation(node, aliases, imported)
            if kind == "linear":
                keywords = {kw.arg: kw.value for kw in node.keywords}
                args += [keywords.get(key) for key in ("input", "weight", "bias")[len(args) :]]
            for i, arg in enumerate(args):
                if kind in ("mm", "bmm", "linear"):
                    while isinstance(arg, ast.Call):
                        op, operands = operation(arg, aliases, imported)
                        if op not in {"contiguous", "transpose", "permute", "t"} or not operands:
                            break
                        arg = operands[0]
                if not isinstance(arg, ast.Name) or arg.id not in names:
                    continue
                if i == 0 and kind == "unsqueeze":
                    hints[arg.id] = 1
                if kind == "index_select" and i == 2:
                    required[arg.id] = 1
                if kind in ("mm", "bmm") and i < 2:
                    required[arg.id] = 2 if kind == "mm" else 3
                elif kind == "linear" and i in (1, 2):
                    required[arg.id] = 3 - i
                elif kind == "permute" and i == 0:
                    required[arg.id] = (
                        len(args[1].elts) if len(args) == 2 and hasattr(args[1], "elts") else len(args) - 1
                    )
                elif kind == "matmul" and i < 2:
                    hints[arg.id] = 2
                if kind == "gather" and i == 2 and isinstance(args[0], ast.Name):
                    hints[arg.id] = hints.get(args[0].id, 2)
                if i == 0 and kind in REDUCE | {"transpose", "softmax", "gather", "size", "chunk", "split"}:
                    axes = [kw.value for kw in node.keywords if kw.arg == "dim"]
                    if kind not in ("chunk", "split", "norm"):
                        axes += args[1 : 3 if kind == "transpose" else 2]
                    for axis in axes:
                        if isinstance(axis, (ast.Constant, ast.UnaryOp, ast.Tuple, ast.List)):
                            for dim in getattr(axis, "elts", [axis]):
                                if not isinstance(dim, (ast.Constant, ast.UnaryOp)):
                                    continue
                                k = ast.literal_eval(dim)
                                if type(k) is int:
                                    minimum[arg.id] = max(minimum.get(arg.id, 1), k + 1, -k)
        elif isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.MatMult):
                for arg in (node.left, node.right):
                    if isinstance(arg, ast.Name):
                        hints[arg.id] = 2
            elif (
                isinstance(node.right, ast.Name)
                and node.right.id not in hints
                and not any(isinstance(n, ast.Name) and n.id == node.right.id for n in ast.walk(node.left))
            ):
                hints[node.right.id] = 1
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], (ast.List, ast.Tuple)):
            if (
                isinstance(node.value, ast.Attribute)
                and node.value.attr == "shape"
                and isinstance(node.value.value, ast.Name)
            ):
                required[node.value.value.id] = len(node.targets[0].elts)
        elif isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and isinstance(node.slice, ast.Tuple):
            minimum[node.value.id] = max(minimum.get(node.value.id, 1), len(node.slice.elts))

    return hints, minimum, required


def bind_parameters(fn, constraints, aliases, imported, scale, adjust):
    params = fn.args.posonlyargs + fn.args.args
    names = [a.arg for a in params]
    if not isinstance(constraints, dict) or constraints.keys() - set(names):
        raise ValueError(f"constraints must use actual parameters {names}")
    defaults = dict(zip(names[len(names) - len(fn.args.defaults) :], map(ast.literal_eval, fn.args.defaults)))
    hints, minimum, required = rank_hints(fn, names, aliases, imported)
    assumptions = []
    inputs, dimensions, inferred = {}, {}, {}
    adjust = adjust or {}

    for arg in params:
        name = arg.arg
        spec = constraints.get(name, {})
        if not isinstance(spec, dict) or spec.keys() - {"rank", "shape", "dtype", "scalar", "distribution", "layout"}:
            raise ValueError(f"{name}: expected rank, shape, dtype, distribution, layout or scalar")
        annotation = ast.unparse(arg.annotation) if arg.annotation else ""
        if name in defaults or "scalar" in spec or annotation in ("float", "bool", "int"):
            if annotation and annotation not in ("float", "int", "bool") and "Tensor" in annotation:
                raise ValueError(f"{name}: expected tensor")
            if spec.keys() - {"scalar"} or ("scalar" not in spec and name not in defaults):
                raise ValueError(f"{name}: provide scalar value")
            inputs[name] = spec.get("scalar", defaults.get(name))
            if type(inputs[name]) not in (int, float, bool) or not math.isfinite(inputs[name]):
                raise ValueError(f"{name}: expected finite scalar")
            continue
        shape = spec.get("shape")
        if "shape" in spec and (not isinstance(shape, list) or any(type(n) is not int or n <= 0 for n in shape)):
            raise ValueError(f"{name}: expected positive shape")
        rank = spec.get(
            "rank",
            len(shape) if shape is not None else required.get(name, max(minimum.get(name, 1), hints.get(name, 2))),
        )
        if (
            type(rank) is not int
            or not 1 <= rank <= 5
            or rank < minimum.get(name, 1)
            or required.get(name, rank) != rank
            or shape is not None
            and len(shape) != rank
        ):
            raise ValueError(f"L{fn.lineno} {name}: conflicting rank {rank}")
        if not isinstance(spec.get("distribution", "normal"), str) or not isinstance(
            spec.get("layout", "contiguous"), str
        ):
            raise ValueError(f"{name}: expected distribution and layout names")
        if "dtype" in spec and (not isinstance(spec["dtype"], str) or spec["dtype"] not in DTYPES):
            raise ValueError(f"{name}: unsupported dtype")
        inferred[name] = {k: v for k, v in spec.items() if k not in ("shape", "rank")}
        if shape is None:
            shape = []
            for i in range(rank):
                key = -len(dimensions) - 1
                size = (2, 3, 5, 5 if scale == 1 else 16 * scale, 32 * scale)[i - rank]
                dimensions[key] = adjust.get((name, i), adjust.get(name, size) if i == rank - 1 else size)
                shape.append(key)
            assumptions.append(f"{name}: rank {rank}, free axes use synthetic sizes unified by operations")
        inputs[name] = Shape(shape, name)

    return inputs, dimensions, inferred, assumptions


def analyze(source, entry, constraints, *, scale=1, adjust=None, limit=CAP):
    tree, fn = parse_entry(source, entry)
    defs = functions(tree)
    aliases = {
        a.asname or a.name.split(".")[0]
        for node in tree.body
        if isinstance(node, ast.Import)
        for a in node.names
        if a.name.startswith("torch")
    }
    imported = {
        a.asname or a.name: a.name
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("torch")
        for a in node.names
    }
    aliases.update(imported)
    inputs, dimensions, inferred, assumptions = bind_parameters(fn, constraints, aliases, imported, scale, adjust)
    hard, unknown, intermediates = [], [], []
    links = {}

    def root(x):
        while x in links:
            x = links[x]
        return x

    def size(x):
        return dimensions.get(root(x), root(x))

    def equal(a, b):
        x, y = root(a), root(b)
        if x != y:
            if x > 0 and y > 0:
                raise ValueError(f"conflicting dimensions {x} and {y}")
            if y > 0:
                links[x] = y
            else:
                links[y] = x
        return root(x)

    def broadcast(a, b):
        if not isinstance(a, Shape) or not isinstance(b, Shape):
            return a if isinstance(a, Shape) else b
        axes = [
            y if x == 1 else x if y == 1 else equal(x, y) for x, y in zip_longest(reversed(a), reversed(b), fillvalue=1)
        ]
        return Shape(reversed(axes))

    # Equal-type groups outlive the operation that joins them. A later bias or
    # matrix operand may be the first source of a concrete dtype.
    groups = {name: {name} for name in inferred}

    def same_type(kind, *sources):
        keys = [key for key in sources if key is not None]
        if not keys:
            return None
        names = set().union(*(groups[key] for key in keys if key in groups))
        types = {key[1:] for key in keys if key.startswith("@")}
        types.update(inferred[name]["dtype"] for name in names if "dtype" in inferred[name])
        if len(types) > 1:
            raise ValueError(f"{kind} dtype conflict for {sorted(names)}: {sorted(types)}")
        for name in names:
            groups[name] = names
            if types:
                inferred[name]["dtype"] = next(iter(types))
        return min(names, default=keys[0])

    def mark(value, **props):
        if not isinstance(value, Shape):
            return
        if "dtype" in props:
            same_type("mask/index", value.type_key, "@" + props.pop("dtype"))
        # Dtype equality does not imply equality of values (e.g. rsqrt(x.square() + eps)).
        if value.type_key not in inferred or ("high" not in props and value is not inputs[value.type_key]):
            return
        spec = inferred[value.type_key]
        for key, setting in props.items():
            if (
                key == "distribution"
                and spec.get(key) in ("positive", "probability")
                and setting in ("positive", "nonzero")
            ):
                continue
            if spec.setdefault(key, setting) != setting:
                raise ValueError(f"{value.type_key}: conflicting {key}, requires {setting}")

    def product(a, b, kind, bias=None):
        hard.append(f"{kind}: contraction axes must match; batch axes broadcast only for matmul")
        if not isinstance(a, Shape) or not isinstance(b, Shape) or not a or not b:
            raise ValueError("matrix operands require tensors")
        if kind in ("mm", "bmm"):
            rank = 2 if kind == "mm" else 3
            if len(a) != rank or len(b) != rank:
                raise ValueError(f"{kind} requires rank {rank}")
            if rank == 3:
                equal(a[0], b[0])
        equal(a[-1], b[-2] if len(b) > 1 else b[-1])
        if len(b) > 1 and root(b[-1]) < 0 and root(b[-1]) not in map(root, a):
            dimensions[root(b[-1])] = 24 * scale
        batch = broadcast(Shape(a[:-2]), Shape(b[:-2]))
        axes = batch + a[-2:-1] + (b[-1:] if len(b) > 1 else ())
        if isinstance(bias, Shape):
            axes = broadcast(Shape(axes), bias)
        return Shape(axes, same_type(kind, a.type_key, b.type_key, bias.type_key if isinstance(bias, Shape) else None))

    def layout(node, kind, x, rest, option):
        if not isinstance(x, Shape):
            raise ValueError(f"{kind} needs tensor")
        rank = len(x)
        dims = list(x)
        if kind in REDUCE:
            offset = int(kind in ("norm", "vector_norm"))
            axis = option("dim", offset)
            keep = option("keepdim", offset + 1, False)
            axes = range(rank) if axis is None else axis if isinstance(axis, tuple) else [axis]
            if any(not -rank <= k < rank for k in axes):
                raise ValueError("reduction dimension out of range")
            reduce = {k % rank for k in axes}
            return x.layout(1 if i in reduce else d for i, d in enumerate(x) if keep or i not in reduce)
        if kind in ("transpose", "t"):
            i, j = option("dim0", 0, 0), option("dim1", 1, 1)
            dims[i], dims[j] = dims[j], dims[i]
        elif kind == "permute":
            order = rest[0] if isinstance(rest[0], tuple) else rest
            if len(order) != rank or {i % rank for i in order} != set(range(rank)):
                raise ValueError("permute must use every axis exactly once")
            dims = [x[i] for i in order]
        elif kind == "unsqueeze":
            dims.insert(option("dim", 0) % (rank + 1), 1)
        elif kind == "squeeze":
            dim = option("dim", 0)
            dims = [d for i, d in enumerate(x) if size(d) != 1 or dim is not None and i != dim % rank]
        elif kind == "flatten":
            start = option("start_dim", 0, 0) % rank
            end = option("end_dim", 1, -1) % rank + 1
            dims[start:end] = [math.prod(map(size, dims[start:end]))]
        elif kind in ("chunk", "split"):
            width = option("chunks" if kind == "chunk" else "split_size_or_sections", 0)
            axis = option("dim", 1, 0) % rank
            n = size(x[axis])
            if isinstance(width, tuple):
                parts = width
            else:
                step = math.ceil(n / width) if kind == "chunk" else width
                if step <= 0 or n > 256 * step:
                    raise ValueError("unsupported split count")
                parts = [min(step, n - i) for i in range(0, n, step)]
            return tuple(x.layout((*x[:axis], i, *x[axis + 1 :])) for i in parts)
        elif kind in ("reshape", "view"):
            target = list(rest[0]) if isinstance(rest[0], tuple) else rest
            unit = math.prod(d for d in target if d != -1)
            total = math.prod(map(size, x))
            if any(d <= 0 and d != -1 for d in target) or target.count(-1) > 1:
                raise ValueError("invalid reshape")
            if -1 not in target and unit != total:
                if all(root(d) < 0 for d in x) and len(target) == rank:
                    for a, b in zip(x, target):
                        equal(a, b)
                else:
                    for d in reversed(x):
                        other = total // size(d) if size(d) else 0
                        if root(d) < 0 and other and unit % other == 0:
                            equal(d, unit // other)
                            break
                    else:
                        raise ValueError(
                            f"reshape requires {unit} elements, got {total}; supply a compatible input shape"
                        )
            if -1 in target:
                if total and total % unit and root(x[-1]) < 0:
                    stride = unit // math.gcd(unit, total // size(x[-1]))
                    dimensions[root(x[-1])] = math.ceil(size(x[-1]) / stride) * stride
                    total = math.prod(map(size, x))
                if total % unit or not total:
                    unknown.append({"line": node.lineno, "multiple": unit, "expression": ast.unparse(node)})
                target[target.index(-1)] = max(1, total // unit)
            dims = target
        else:
            raise ValueError(f"unsupported operation {kind}")
        return x.layout(dims)

    def apply(node, kind, args, kw):
        if not args:
            raise ValueError(f"unsupported operation {kind}")
        x, *rest = args

        def option(key, i, default=None):
            return kw.get(key, rest[i] if len(rest) > i else default)

        hard.append(f"L{node.lineno} {ast.unparse(node)}")
        if kind == "size":
            dims = tuple(size(d) for d in x)
            return dims[rest[0]] if rest else dims
        if kind in ("matmul", "mm", "bmm", "linear"):
            w = rest[0]
            if kind == "linear":
                if len(w) != 2:
                    raise ValueError("linear weight must be a matrix")
                return product(x, w.layout(reversed(w)), kind, option("bias", 1))
            return product(x, w, kind)
        if kind in ("where", "masked_fill"):
            condition = x if kind == "where" else option("mask", 0)
            mark(condition, dtype="bool")
            return (
                broadcast(broadcast(condition, rest[0]), rest[1])
                if kind == "where"
                else x.layout(broadcast(x, condition))
            )
        if kind in ("gather", "index_select"):
            axis = option("dim", 0)
            index = option("index", 1)
            mark(index, dtype="int64", distribution="index", high=x[axis])
            if kind == "index_select":
                return x.layout((*x[: axis % len(x)], *index, *x[axis % len(x) + 1 :]))
            if len(index) != len(x):
                raise ValueError("gather rank mismatch")
            for j, axis_size in enumerate(index):
                if j != axis % len(x) and (axis_size < 0 or size(axis_size) > size(x[j])):
                    equal(axis_size, x[j])
            return x.layout(index)
        if kind in ("cat", "stack"):
            axis = option("dim", 0, 0) % (len(x[0]) + (kind == "stack"))
            dims = list(x[0])
            for part in x[1:]:
                for j, d in enumerate(part):
                    if kind == "stack" or j != axis:
                        equal(d, dims[j])
            if kind == "cat":
                dims[axis] = sum(size(part[axis]) for part in x)
            else:
                dims.insert(axis, len(x))
            return Shape(dims)
        if kind in UNARY:
            if kind in ("sqrt", "rsqrt", "log", "log1p"):
                mark(x, distribution="positive")
            if kind in CASTS:
                return Shape(x, "@" + CASTS[kind])
            if kind in ("to", "type_as"):
                target = option("dtype", 0, "device")
                if isinstance(target, Shape):
                    return Shape(x, target.type_key)
                if target in DTYPES or target in CASTS:
                    return Shape(x, "@" + CASTS.get(target, target))
                if target != "device":
                    raise ValueError("unsupported dtype conversion")
            return x.layout(x)
        if kind in ("add", "sub", "mul", "div", "maximum", "minimum"):
            if kind == "div":
                mark(rest[0], distribution="nonzero")
            return broadcast(x, rest[0])
        return layout(node, kind, x, rest, option)

    def run(func, values, stack):
        if func.name in stack:
            raise ValueError("recursive entry unsupported")
        stack = (*stack, func.name)
        env = dict(values)

        def expr(node):
            result = evaluate(node)
            if (
                isinstance(result, Shape)
                and not isinstance(node, ast.Name)
                and not (isinstance(node, ast.Attribute) and node.attr == "dtype")
            ):
                intermediates.append(result)
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
                hard.append(f"L{node.lineno} contraction + batch broadcast: {ast.unparse(node)}")
            return result

        def evaluate(node):
            if isinstance(node, ast.Name):
                if node.id not in env:
                    raise ValueError(f"undefined variable {node.id}")
                return env[node.id]
            if isinstance(node, ast.Constant):
                return node.value
            if isinstance(node, (ast.List, ast.Tuple)):
                return tuple(expr(x) for x in node.elts)
            if isinstance(node, ast.UnaryOp):
                x = expr(node.operand)
                if isinstance(node.op, ast.Invert):
                    mark(x, dtype="bool")
                return -x if isinstance(node.op, ast.USub) and not isinstance(x, Shape) else x
            if isinstance(node, ast.Attribute):
                if isinstance(node.value, ast.Name) and node.value.id in aliases:
                    return node.attr
                x = expr(node.value)
                if node.attr == "T":
                    return x.layout(reversed(x))
                if node.attr == "shape":
                    return tuple(size(i) for i in x)
                if node.attr == "dtype":
                    return x
                if node.attr == "device":
                    return node.attr
            if isinstance(node, ast.Subscript):
                x = expr(node.value)
                if not isinstance(x, Shape):
                    return x[expr(node.slice)]
                dims = list(x)
                at = 0
                idx = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
                for part in idx:
                    if isinstance(part, ast.Slice):
                        if part.lower or part.upper or part.step:
                            sl = slice(*(expr(n) if n else None for n in (part.lower, part.upper, part.step)))
                            dims[at] = len(range(size(dims[at]))[sl])
                        at += 1
                    else:
                        key = expr(part)
                        if key is Ellipsis:
                            at = len(x) - (len(idx) - idx.index(part) - 1)
                        elif key is None:
                            dims.insert(at, 1)
                            at += 1
                        elif isinstance(key, Shape):
                            mark(key, dtype="int64", distribution="index", high=dims[at])
                            dims[at : at + 1] = key
                            at += len(key)
                        else:
                            if not -size(dims[at]) <= key < size(dims[at]):
                                raise ValueError("index outside dimension")
                            dims.pop(at)
                return x.layout(dims)
            if isinstance(node, (ast.BinOp, ast.Compare)):
                a = expr(node.left)
                b = expr(node.right if isinstance(node, ast.BinOp) else node.comparators[0])
                if isinstance(node, ast.BinOp):
                    if isinstance(node.op, ast.MatMult):
                        return product(a, b, "matmul")
                    if not isinstance(a, Shape) and not isinstance(b, Shape):
                        return {
                            ast.Add: operator.add,
                            ast.Sub: operator.sub,
                            ast.Mult: operator.mul,
                            ast.FloorDiv: operator.floordiv,
                            ast.Div: operator.truediv,
                        }[type(node.op)](a, b)
                    if isinstance(node.op, ast.Div):
                        mark(b, distribution="nonzero")
                hard.append(f"L{node.lineno} broadcast {ast.unparse(node)}")
                return broadcast(a, b)
            if not isinstance(node, ast.Call):
                raise ValueError(f"unsupported expression {ast.unparse(node)}")
            kind, operands = operation(node, aliases, imported)
            args = [expr(x) for x in operands]
            kw = {k.arg: expr(k.value) for k in node.keywords}
            if kind == "linear" and kind not in defs:
                if not args:
                    args.append(kw.pop("input"))
                if len(args) == 1:
                    args.append(kw.pop("weight"))
            if kind in defs:
                _, helper = parse_entry(source, kind)
                keys = [a.arg for a in helper.args.posonlyargs + helper.args.args]
                bound = dict(
                    zip(keys[len(keys) - len(helper.args.defaults) :], map(ast.literal_eval, helper.args.defaults))
                )
                bound.update(zip(keys, args))
                bound.update(kw)
                return run(helper, bound, stack)
            return apply(node, kind, args, kw)

        for stmt in func.body:
            try:
                if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
                    continue
                if isinstance(stmt, ast.Raise):
                    raise ValueError(f"source raises {ast.unparse(stmt.exc)}")
                if isinstance(stmt, ast.Return):
                    return expr(stmt.value)
                if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
                    raise ValueError(f"unsupported statement {type(stmt).__name__}")
                result = expr(stmt.value)
                target = stmt.targets[0]
                if isinstance(target, ast.Name):
                    env[target.id] = result
                else:
                    for arg, value in zip(target.elts, result, strict=True):
                        env[arg.id] = value
            except (KeyError, IndexError, TypeError, AttributeError, ZeroDivisionError, ValueError) as error:
                raise ValueError(f"L{stmt.lineno} {ast.unparse(stmt)}: {error}") from error
        raise ValueError("missing return")

    output = run(fn, inputs, ())
    if not isinstance(output, Shape) and not (isinstance(output, tuple) and any(isinstance(x, Shape) for x in output)):
        raise ValueError("a tensor or tuple output is required")
    if not any(isinstance(value, Shape) for value in inputs.values()):
        raise ValueError("an input tensor is required")
    args = []
    for name, value in inputs.items():
        if not isinstance(value, Shape):
            args.append({"scalar": value})
            continue
        props = inferred[name]
        if "high" in props:
            props["high"] = size(props["high"])
        spec = {"shape": list(map(size, value)), "dtype": "float32", "device": "cuda", **props}
        if spec["dtype"] == "int64" and "high" not in spec:
            raise ValueError(f"{name}: integer data requires a known index range")
        if not all(d > 0 for d in spec["shape"]):
            raise ValueError(f"{name}: empty input shape")
        args.append(spec)
    # Budget copies and comparison storage as well as shape-changing intermediates.
    peak = sum(math.prod(map(size, s)) for s in intermediates)
    memory = 16 * sum(math.prod(a["shape"]) for a in args if "shape" in a) + 24 * peak
    if memory > limit:
        raise MemoryError(
            f"L{fn.lineno} {entry}: estimated {memory} bytes exceeds GPU budget {limit}; supply smaller input shapes"
        )
    return {
        "args": args,
        "parameters": list(inputs),
        "hard": hard,
        "unresolved": unknown,
        "assumptions": assumptions,
        "estimated_bytes": memory,
    }


def check_concrete(source, entry, names, args, limit):
    """Replay shape algebra with fixed dimensions, including slices evaluated before later unifications."""
    fixed = {
        name: {k: arg[k] for k in ("scalar", "shape", "dtype") if k in arg}
        for name, arg in zip(names, args, strict=True)
    }
    return analyze(source, entry, fixed, limit=limit)["unresolved"]


def infer(source, entry, constraints, *, scale=1, adjust=None, limit=CAP):
    """Resolve slice-dependent reshape constraints locally at each scale, without GPU trials."""
    adjustments = dict(adjust or {})

    def solve(overrides):
        result = analyze(source, entry, constraints, scale=scale, adjust=overrides, limit=limit)
        if not result["unresolved"]:
            result["unresolved"] = check_concrete(source, entry, result["parameters"], result["args"], limit)
        return result

    result = solve(adjustments)

    # A slice turns a symbolic axis into a concrete length. Re-evaluate the
    # original expression rather than guessing the inverse of slice/permute.
    def alternatives(multiple):
        axes = [
            (name, i, arg["shape"][i])
            for name, arg in zip(result["parameters"], result["args"], strict=True)
            if "shape" in arg and "shape" not in constraints.get(name, {})
            for i in reversed(range(len(arg["shape"])))
        ]
        if not axes:
            return
        for delta in range(1, multiple + 1):
            for name, axis, width in axes:
                yield (name, axis), width + delta
                if width > delta:
                    yield (name, axis), width - delta
                # Large divisors may be further than the local search radius.
                if width < multiple:
                    yield (name, axis), multiple + delta

    while result["unresolved"]:
        issue = result["unresolved"][0]
        for key, width in islice(alternatives(issue["multiple"]), 128):
            try:
                trial = solve({**adjustments, key: width})
            except (ValueError, MemoryError):
                continue  # This size violates a different hard constraint or the byte limit.
            if issue not in trial["unresolved"] and len(trial["unresolved"]) < len(result["unresolved"]):
                result = trial
                adjustments[key] = width
                break
        else:
            raise ValueError(
                f"L{issue['line']} {issue['expression']}: reshape requires a positive multiple of "
                f"{issue['multiple']} elements; supply a compatible shape for {result['parameters']}"
            )
    return result


def preview_inputs(source, entry, constraints):
    options = entries(source)
    if not entry and len(options) > 1:
        return {"choose_entry": options}
    entry = resolve(source, entry).name
    return {
        "entry": entry,
        "options": options,
        "requires_probe": True,
        "scenarios": list(ROLES),
        "constraints": constraints,
        **infer(source, entry, constraints),
    }
