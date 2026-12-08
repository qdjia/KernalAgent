"""Sealed, local PyTorch edits proposed from visible profiling evidence."""

import ast
from textwrap import indent

from .source_rules import parse_entry
from .source_task import audit_call

TORCH_OPS = ("abs", "add", "addcmul", "clamp", "exp", "gelu", "maximum", "minimum", "mul", "relu", "rsqrt", "sigmoid",
             "silu", "softmax", "sqrt", "square", "sub", "tanh", "where")
METHODS = ("abs", "clamp", "contiguous", "exp", "float", "mean", "reshape", "sigmoid", "square", "sum", "tanh", "to")
TORCH_CALLS = {f"torch{ns}.{op}" for ns in ("", ".nn.functional") for op in TORCH_OPS}
EXPRESSIONS = (ast.Expression, ast.Name, ast.Load, ast.Constant, ast.Call, ast.Attribute, ast.keyword, ast.Tuple, ast.List,
               ast.BinOp, ast.UnaryOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.UAdd, ast.USub)


def attribute_path(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{attribute_path(node.value)}.{node.attr}"
    return ""


def apply_proposal(source, entry, proposal, facts):
    if not isinstance(proposal, dict) or proposal.keys() != {"start_line", "end_line", "replacement", "hypothesis", "fact_ids"}:
        raise ValueError("expected start_line, end_line, replacement, hypothesis, fact_ids")
    start, end, text = (proposal[key] for key in ("start_line", "end_line", "replacement"))
    refs, hypothesis = proposal["fact_ids"], proposal["hypothesis"]
    if (type(start) is not int or type(end) is not int or start > end or not isinstance(text, str) or len(text) > 4000 or
            not isinstance(refs, list) or not refs or not all(isinstance(ref, str) and ref in facts for ref in refs)):
        raise ValueError("proposal range, replacement or hotspot citations invalid")
    if not isinstance(hypothesis, str) or not hypothesis.strip() or len(hypothesis) > 500:
        raise ValueError("hypothesis must be one concise sentence of at most 500 characters")
    if not any(start <= facts[ref]["line"] <= end for ref in refs):
        raise ValueError("at least one cited hotspot must lie in the changed lines")
    tree, fn = parse_entry(source, entry)
    touched = [stmt for stmt in fn.body if stmt.lineno <= end and stmt.end_lineno >= start]
    lines = source.splitlines(keepends=True)
    if not touched or touched[0].lineno != start or touched[-1].end_lineno != end or lines[start - 1][:touched[0].col_offset].strip():
        raise ValueError("change complete statements directly inside the entry function")
    try:
        replacement = ast.parse(text).body
    except SyntaxError as error:
        raise ValueError(f"replacement syntax at line {error.lineno}: {error.msg}") from error
    if not replacement or any(isinstance(stmt, ast.Return) for stmt in touched) != isinstance(replacement[-1], ast.Return):
        raise ValueError("replacement must preserve the return boundary")

    # Permit straight-line tensor calculations over local inputs, without arbitrary Python execution.
    locals_ = {arg.arg for arg in (*fn.args.posonlyargs, *fn.args.args)}
    locals_.update(stmt.targets[0].id for stmt in fn.body if stmt.end_lineno < start and isinstance(stmt, ast.Assign)
                   and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name))
    if any(isinstance(stmt, ast.Import) and any(alias.name == "torch" and alias.asname in (None, "torch") for alias in stmt.names)
           for stmt in tree.body) and "torch" not in locals_:
        locals_.add("torch")
    for index, stmt in enumerate(replacement):
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            target = stmt.targets[0].id
            if target == "torch" or target.startswith("_"):
                raise ValueError(f"unsupported assignment target: {target}")
        elif isinstance(stmt, ast.Return) and index == len(replacement) - 1 and stmt.value is not None:
            target = None
        else:
            raise ValueError("replacement allows only local assignments and a final return")
        nodes = tuple(ast.walk(stmt.value))
        call_attributes = {id(node.func) for node in nodes if isinstance(node, ast.Call)}
        namespace_attributes = {id(node.value) for node in nodes if isinstance(node, ast.Attribute)
                                and attribute_path(node.value) in ("torch.nn", "torch.nn.functional")}
        attributes = call_attributes | namespace_attributes
        for node in nodes:
            if not isinstance(node, EXPRESSIONS) or (isinstance(node, ast.Name) and node.id not in locals_):
                raise ValueError(f"unsupported expression or non-local name: {ast.unparse(node)}")
            if isinstance(node, ast.Call):
                path = attribute_path(node.func)
                if path not in TORCH_CALLS and not (isinstance(node.func, ast.Attribute) and node.func.attr in METHODS
                                        and isinstance(node.func.value, (ast.Name, ast.Call, ast.BinOp))
                                        and attribute_path(node.func.value) != "torch"):
                    raise ValueError(f"unsupported call: {path}")
            if isinstance(node, ast.Attribute) and id(node) not in attributes and node.attr not in ("shape", "dtype"):
                raise ValueError(f"unsupported tensor attribute: {node.attr}")
        if target:
            locals_.add(target)
    prefix = lines[start - 1][:touched[0].col_offset]
    code = "".join(lines[:start - 1]) + indent(text.rstrip(), prefix) + "\n" + "".join(lines[end:])
    try:
        compile(code, "candidate.py", "exec")
    except SyntaxError as error:
        raise ValueError(f"candidate syntax at line {error.lineno}: {error.msg}") from error
    if code == source:
        raise ValueError("proposal does not change the source")
    return code


def visible_evidence(profiles, inputs, holdouts, frozen=None):
    facts = {row["id"]: row for profile in profiles if profile["name"] not in holdouts
             for row in profile["rows"] if row["line"] is not None and row["cuda_us"] > 0}
    layouts = {case["name"]: [{key: arg[key] for key in ("shape", "stride", "dtype") if key in arg} for arg in case["args"]]
               for case in inputs["scenarios"] if case["name"] not in holdouts}
    return (frozen["facts"] if frozen else dict(list(facts.items())[:32])), layouts


def propose(source, entry, goal, previous, choices, slot, plan, facts, layouts, journal, model, turn, backend):
    frozen = plan["frozen"]
    action = {"candidate_id": slot, "reason": "sealed_proposal_replay" if frozen else "model_proposal",
              "changed_order": False, "audit": None, "proposal": frozen["proposal"] if frozen else None}
    if frozen:
        apply_proposal(source, entry, action["proposal"], facts)
        return action
    feedback = []
    for trial, choice in zip(previous, choices, strict=True):
        visible = {name: check for name, check in trial["correctness"].items() if name not in plan["holdouts"]}
        perf = {name: {key: row[key] for key in ("verdict", "speedup", "threshold_ms")}
                for name, row in trial["measurements"].items() if name not in plan["holdouts"]}
        feedback.append({"outcome": trial["outcome"], "proposal": choice["proposal"], "rejection": choice["audit"].get("detail"),
                         "correctness": visible, "performance": perf})

    def validate(value):
        code = apply_proposal(source, entry, value, facts)
        if any(row["proposal"] and apply_proposal(source, entry, row["proposal"], facts) == code for row in feedback):
            raise ValueError("revision repeated the previous proposal")
        return value

    prompt = ('Propose one concrete change that can reduce the measured eager PyTorch operator calls or tensor copies. '
              'Inlining Python assignments or reordering commutative operands does not fuse eager kernels. Consider equivalent library primitives. '
              'Small floating-point rounding differences within tolerance are allowed. '
              'Change one contiguous range of complete statements inside the entry. Return JSON only with '
              'start_line, end_line (inclusive actual line numbers), replacement (unindented statements), hypothesis, and fact_ids '
              '(array of exact measured hotspot IDs including one on a changed line). Keep the signature and output layout. '
              'The replacement must differ from the original; hypothesis is one concise sentence. '
              'Use straight-line local assignments, torch tensor operations, and return only when replacing the original return. '
              f'Allowed torch or torch.nn.functional operation names: {", ".join(TORCH_OPS)}. Do not import or define anything.')
    payload = {"goal": goal, "entry": entry, "source_lines": dict(enumerate(source.splitlines(), 1)),
               "input_layouts": layouts, "hotspots": list(facts.values()),
               "primitive_contracts": {"torch.addcmul(a,b,c)": "a + b*c", "torch.nn.functional.silu(x)": "x*sigmoid(x)",
                                       "torch.rsqrt(x)": "1/sqrt(x)", "torch.square(x)": "x*x"},
               "previous_attempts": feedback}
    action["audit"] = audit_call(journal, turn, "planner", model, prompt, payload, validate, backend=backend)
    action["proposal"] = action["audit"].get("output")
    return action
