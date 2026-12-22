"""Conservative AST rewrites for straight-line PyTorch inference expressions."""

import ast
import math
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Rewrite:
    rule: str
    first: int
    last: int
    arguments: tuple[str, ...]
    scale: float | None = None
    helper_lines: tuple[int, int] | None = None

    @property
    def id(self):
        return f"{self.rule}:L{self.first}"


def validate_source_filename(filename):
    if not re.fullmatch(r"[\w.-]{1,80}\.py", filename) or filename == "..py":
        raise ValueError("source filename must be a simple .py basename")


def parse_entry(source, entry):
    if not entry.isidentifier():
        raise ValueError("entry must be a Python identifier")
    tree = ast.parse(source)
    definitions = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == entry]
    if len(definitions) != 1 or not isinstance(definitions[0], ast.FunctionDef):
        raise ValueError("entry must name one synchronous top-level function")
    fn = definitions[0]
    args = fn.args
    if fn.decorator_list or args.vararg or args.kwarg or args.kwonlyargs or not (args.posonlyargs or args.args):
        raise ValueError("entry requires explicit positional tensor parameters without decorators")
    for default in args.defaults:
        if not isinstance(default, (ast.Constant, ast.UnaryOp)) or type(ast.literal_eval(default)) not in (bool, int, float):
            raise ValueError("only literal numeric and boolean defaults are supported")
    return tree, fn


def name(node):
    return node.id if isinstance(node, ast.Name) else None


def method(node, owner, attribute, positional=(), keywords=None):
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
        return False
    if name(node.func.value) != owner or node.func.attr != attribute:
        return False
    try:
        return tuple(ast.literal_eval(arg) for arg in node.args) == positional and {
            kw.arg: ast.literal_eval(kw.value) for kw in node.keywords
        } == (keywords or {}) and len(node.keywords) == len(keywords or {})
    except (ValueError, SyntaxError):
        return False


def match_softmax(first, second, final):
    shifted, subtraction = first
    weights, exponent = second
    if not isinstance(subtraction, ast.BinOp) or not isinstance(subtraction.op, ast.Sub):
        return None
    source = name(subtraction.left)
    settings = {"dim": -1, "keepdim": True}
    if (source and method(subtraction.right, source, "amax", keywords=settings) and method(exponent, shifted, "exp")
        and isinstance(final, ast.BinOp) and isinstance(final.op, ast.Div) and name(final.left) == weights
        and method(final.right, weights, "sum", keywords=settings)):
        return (source,), None
    return None


def match_attention(first, second, final):
    scores, scaled = first
    weights, softmax = second
    if not isinstance(scaled, ast.BinOp) or not isinstance(scaled.op, ast.Mult) or not isinstance(scaled.right, ast.Constant):
        return None
    scale, dot = scaled.right.value, scaled.left
    if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
        return None
    if not isinstance(dot, ast.BinOp) or not isinstance(dot.op, ast.MatMult) or not isinstance(dot.right, ast.Call):
        return None
    query = name(dot.left)
    key = name(dot.right.func.value) if isinstance(dot.right.func, ast.Attribute) else None
    if (not query or not key or not method(dot.right, key, "transpose", (-2, -1)) or not isinstance(softmax, ast.Call)
        or not isinstance(softmax.func, ast.Attribute) or name(softmax.func.value) != "torch" or softmax.func.attr != "softmax"
        or len(softmax.args) != 1 or name(softmax.args[0]) != scores or len(softmax.keywords) != 1
        or softmax.keywords[0].arg != "dim" or ast.dump(softmax.keywords[0].value) != ast.dump(ast.parse("-1", mode="eval").body)):
        return None
    if isinstance(final, ast.BinOp) and isinstance(final.op, ast.MatMult) and name(final.left) == weights and name(final.right):
        return (query, key, name(final.right)), float(scale)
    return None


def match_rms_norm(fn, source):
    # Require the complete Llama forward expression, including cast-back before the weight.
    args = ("hidden_states", "weight", "variance_epsilon")
    if tuple(arg.arg for arg in (*fn.args.posonlyargs, *fn.args.args)) != args:
        return None
    expected = ast.parse("""input_dtype = hidden_states.dtype
hidden_states = hidden_states.to(torch.float32)
variance = hidden_states.pow(2).mean(-1, keepdim=True)
hidden_states = hidden_states * torch.rsqrt(variance + variance_epsilon)
_output = weight * hidden_states.to(input_dtype)
""").body
    if (len(fn.body) != len(expected) or not isinstance(fn.body[-1], ast.Return) or
            [ast.dump(stmt) for stmt in fn.body[:-1]] != [ast.dump(stmt) for stmt in expected[:-1]] or
            ast.dump(fn.body[-1].value) != ast.dump(expected[-1].value)):
        return None
    first, last = fn.body[2:4]
    lines = source.splitlines()
    if first.end_lineno >= last.lineno or lines[first.lineno - 1][:first.col_offset].strip() or lines[last.end_lineno - 1][last.end_col_offset:].strip():
        return None
    return Rewrite("rms_norm", first.lineno, last.end_lineno, args)


def match_llama_eager(tree, fn):
    args = ("query", "key", "value", "attention_mask", "scaling", "dropout", "num_key_value_groups", "training")
    if tuple(arg.arg for arg in (*fn.args.posonlyargs, *fn.args.args)) != args:
        return None
    forward = ast.parse("""key_states = repeat_kv(key, num_key_value_groups)
value_states = repeat_kv(value, num_key_value_groups)
attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
if attention_mask is not None:
    causal_mask = attention_mask[:, :, :, :key_states.shape[-2]]
    attn_weights = attn_weights + causal_mask
attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=training)
attn_output = torch.matmul(attn_weights, value_states)
attn_output = attn_output.transpose(1, 2).contiguous()
return attn_output, attn_weights
""")
    if [ast.dump(stmt) for stmt in fn.body] != [ast.dump(stmt) for stmt in forward.body]:
        return None
    helpers = [item for item in tree.body if isinstance(item, ast.FunctionDef) and item.name == "repeat_kv"]
    helper = ast.parse("""batch, num_key_value_heads, slen, head_dim = hidden_states.shape
if n_rep == 1:
    return hidden_states
hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
""")
    if len(helpers) != 1:
        return None
    repeat = helpers[0]
    body = repeat.body[1:] if ast.get_docstring(repeat) is not None else repeat.body
    if [ast.dump(stmt) for stmt in body] != [ast.dump(stmt) for stmt in helper.body]:
        return None
    return Rewrite("llama_gqa", fn.body[0].lineno, fn.body[6].end_lineno, args, helper_lines=(repeat.lineno, repeat.end_lineno))


def find_rewrites(source, entry):
    tree, fn = parse_entry(source, entry)
    torch_imported = any(isinstance(node, ast.Import) and any(alias.name == "torch" and alias.asname in (None, "torch")
                         for alias in node.names) for node in tree.body)
    if not torch_imported or any((isinstance(node, ast.Name) and node.id == "torch" and isinstance(node.ctx, ast.Store))
                                or (isinstance(node, ast.arg) and node.arg == "torch") for node in ast.walk(tree)):
        return []
    if rms_norm := match_rms_norm(fn, source):
        return [rms_norm]
    if eager := match_llama_eager(tree, fn):
        return [eager]
    result = []
    for index, (first, second, final) in enumerate(zip(fn.body, fn.body[1:], fn.body[2:])):
        if not all(isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and name(stmt.targets[0]) for stmt in (first, second)):
            continue
        if not isinstance(final, (ast.Return, ast.Assign)) or final.value is None:
            continue
        if isinstance(final, ast.Assign) and (len(final.targets) != 1 or name(final.targets[0]) is None):
            continue
        # Only replace complete physical lines, preserving surrounding code and formatting.
        lines = source.splitlines()
        prefix = lines[first.lineno - 1][:first.col_offset]
        if prefix.strip() or lines[final.end_lineno - 1][final.end_col_offset:].strip():
            continue
        if not first.end_lineno < second.lineno <= second.end_lineno < final.lineno:
            continue
        temps = {name(first.targets[0]), name(second.targets[0])}
        other = [*fn.body[:index], *fn.body[index + 3:]]
        if len(temps) != 2 or any(isinstance(node, ast.Name) and node.id in temps for stmt in other for node in ast.walk(stmt)):
            continue
        for rule, match in (("softmax", match_softmax), ("sdpa", match_attention)):
            found = match((name(first.targets[0]), first.value), (name(second.targets[0]), second.value), final.value)
            rebound = found and any(isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id in found[0]
                                    for stmt in fn.body[:index] for node in ast.walk(stmt))
            if found and not rebound and not temps.intersection(found[0]):
                result.append(Rewrite(rule, first.lineno, final.end_lineno, *found))
    return result


def rewrite_source(source, entry, rewrite):
    _, fn = parse_entry(source, entry)
    if rewrite.rule == "llama_gqa":
        lines = source.splitlines(keepends=True)
        preserved = "".join(lines[fn.body[2].end_lineno:fn.body[5].end_lineno]).replace("key_states.shape[-2]", "key.shape[-2]")
        lines[rewrite.first - 1:rewrite.last] = [
            "    batch, heads, query_length, width = query.shape\n"
            "    kv_heads, key_length = key.shape[1:3]\n"
            "    rows = num_key_value_groups * query_length\n"
            "    grouped_query = query.reshape(batch, kv_heads, rows, width)\n"
            "    scores = torch.matmul(grouped_query, key.transpose(2, 3))\n"
            "    attn_weights = scores.reshape(batch, heads, query_length, key_length) * scaling\n",
            preserved,
            "    grouped_weights = attn_weights.reshape(batch, kv_heads, rows, key_length)\n"
            "    attn_output = torch.matmul(grouped_weights, value).reshape(batch, heads, query_length, width)\n",
        ]
        return "".join(lines)
    final = next(stmt for stmt in fn.body if stmt.end_lineno == rewrite.last)
    lhs = "return " if isinstance(final, ast.Return) else f"{name(final.targets[0])} = "
    if rewrite.rule == "softmax":
        expression = f"torch.softmax({rewrite.arguments[0]}, dim=-1)"
    elif rewrite.rule == "rms_norm":
        expression = "torch.nn.functional.rms_norm(hidden_states, (hidden_states.shape[-1],), eps=variance_epsilon)"
    else:
        args = ", ".join(rewrite.arguments)
        # The matched matmul produces a contiguous output for the supported input layout.
        expression = (f"torch.nn.functional.scaled_dot_product_attention({args}, attn_mask=None, "
                      f"dropout_p=0.0, is_causal=False, scale={rewrite.scale!r}).contiguous()")
    lines = source.splitlines(keepends=True)
    indentation = lines[rewrite.first - 1][:final.col_offset]
    ending = "\r\n" if lines[rewrite.last - 1].endswith("\r\n") else "\n"
    lines[rewrite.first - 1:rewrite.last] = [indentation + lhs + expression + ending]
    return "".join(lines)
