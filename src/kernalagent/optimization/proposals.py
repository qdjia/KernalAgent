"""Sealed, local PyTorch edits proposed from visible profiling evidence."""

import ast
import hashlib
import json
from collections import Counter
from textwrap import dedent, indent

from kernalagent.agent.feedback import paired_facts
from kernalagent.optimization.generation import CASTS, ast_id
from kernalagent.optimization.rules import parse_entry
from kernalagent.agent.decision import audit_call
from kernalagent.analysis.execution import execution_facts

TORCH_OPS = ("abs", "add", "addcmul", "addmm", "mm", "matmul", "logsumexp", "lerp", "clamp", "exp", "gelu", "maximum", "minimum", "mul", "relu", "rsqrt", "sigmoid",
             "silu", "softmax", "sqrt", "square", "sub", "tanh", "where")
METHODS = ("addmm", "abs", "clamp", "contiguous", "exp", "float", "mean", "reshape", "sigmoid", "square", "sum", "tanh", "to")
TORCH_CALLS = {f"torch{ns}.{op}" for ns in ("", ".nn.functional") for op in TORCH_OPS}
STRATEGIES = ("legacy", "contextual")
CONTEXT_LIMIT = 32 * 1024
CONTEXT_REJECTION = f"visible context exceeds {CONTEXT_LIMIT // 1024} KiB"
DIV_CONTRACT = "Use a / b or torch.div(a, b); only explicit None is allowed for out or rounding_mode. Preserve input promotion and explicit casts."
EXPRESSIONS = (ast.Expression, ast.Name, ast.Load, ast.Constant, ast.Call, ast.Attribute, ast.keyword, ast.Tuple, ast.List,
               ast.BinOp, ast.UnaryOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.MatMult, ast.UAdd, ast.USub)


def attribute_path(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{attribute_path(node.value)}.{node.attr}"
    return ""


def local_names(function):
    return {arg.arg for arg in (*function.args.posonlyargs, *function.args.args)}


def assigned_names(statements):
    return {stmt.targets[0].id for stmt in statements if isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)}


def tensor_body(statements, names, retained=(), *, protected=(), helper=False, allow_div=False):
    calls_left = Counter(map(ast.dump, retained))
    extra_nodes = (ast.Subscript, ast.Slice, ast.FloorDiv) if helper else ()
    ops = TORCH_CALLS | {"torch.cat"} if helper else TORCH_CALLS
    for index, stmt in enumerate(statements):
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            target = stmt.targets[0].id
            if target == "torch" or target.startswith("_") or target in protected:
                raise ValueError(f"unsupported assignment target: {target}")
        elif isinstance(stmt, ast.Return) and index == len(statements) - 1 and stmt.value is not None:
            target = None
        else:
            raise ValueError("replacement allows only local assignments and a final return")
        nodes = tuple(ast.walk(stmt.value))
        attributes = {id(node.func) for node in nodes if isinstance(node, ast.Call)}
        attributes.update(id(node.value) for node in nodes if isinstance(node, ast.Attribute)
                          and attribute_path(node.value) in ("torch.nn", "torch.nn.functional"))
        kept = set()
        for node in nodes:
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                key = ast.dump(node)
                if calls_left[key]:
                    calls_left[key] -= 1
                    kept.add(id(node.func))
        for node in nodes:
            if (not isinstance(node, EXPRESSIONS + extra_nodes) or
                    (isinstance(node, ast.Name) and node.id not in names and id(node) not in kept)):
                raise ValueError(f"unsupported expression or non-local name: {ast.unparse(node)}")
            if isinstance(node, ast.Call):
                path = attribute_path(node.func)
                if path == "torch.div" and allow_div:
                    if len(node.args) != 2 or any(kw.arg not in {"out", "rounding_mode"} or
                                                  not isinstance(kw.value, ast.Constant) or kw.value.value is not None
                                                  for kw in node.keywords):
                        raise ValueError(f"unsupported torch.div arguments. {DIV_CONTRACT}")
                    continue
                if path not in ops and id(node.func) not in kept and not (
                        isinstance(node.func, ast.Attribute) and node.func.attr in METHODS
                        and isinstance(node.func.value, (ast.Name, ast.Call, ast.BinOp))
                        and attribute_path(node.func.value) != "torch"):
                    raise ValueError(f"unsupported call: {path}")
            if isinstance(node, ast.Attribute) and id(node) not in attributes and node.attr not in ("shape", "dtype"):
                raise ValueError(f"unsupported tensor attribute: {node.attr}")
        if target:
            names.add(target)


def retained_helpers(tree, function):
    rebound = local_names(function) | assigned_names(function.body) | assigned_names(tree.body)
    direct = [node for stmt in function.body if isinstance(stmt, (ast.Assign, ast.Return))
              for node in ast.walk(stmt) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)]
    helpers = {}
    definitions = {node.name: node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    for definition in definitions.values():
        if not isinstance(definition, ast.FunctionDef) or definition.name in rebound or definition is function:
            continue
        calls = [call for call in direct if call.func.id == definition.name]
        args = definition.args
        if not calls or definition.decorator_list or args.vararg or args.kwarg or args.kwonlyargs or args.defaults:
            continue
        body = definition.body[1:] if ast.get_docstring(definition) is not None else definition.body
        if not body or not isinstance(body[-1], ast.Return):
            continue
        try:
            tensor_body(body, local_names(definition) | {"torch"}, helper=True)
        except ValueError:
            continue
        helpers[definition.name] = (definition, calls)
    return helpers


def apply_proposal(source, entry, proposal, facts, *, strategy="contextual"):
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
    if strategy == "contextual":
        text = dedent(text)
    try:
        replacement = ast.parse(text).body
    except SyntaxError as error:
        raise ValueError(f"replacement syntax at line {error.lineno}: {error.msg}") from error
    if not replacement or any(isinstance(stmt, ast.Return) for stmt in touched) != isinstance(replacement[-1], ast.Return):
        raise ValueError("replacement must preserve the return boundary")

    # Permit straight-line tensor calculations over local inputs, without arbitrary Python execution.
    locals_ = local_names(fn) | assigned_names(stmt for stmt in fn.body if stmt.end_lineno < start)
    if any(isinstance(stmt, ast.Import) and any(alias.name == "torch" and alias.asname in (None, "torch") for alias in stmt.names)
           for stmt in tree.body) and "torch" not in locals_:
        locals_.add("torch")
    helpers = retained_helpers(tree, fn) if strategy == "contextual" else {}
    retained = [call for _, calls in helpers.values() for call in calls if start <= call.lineno <= end]
    tensor_body(replacement, locals_, retained, protected=helpers, allow_div=strategy == "contextual")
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
             for row in profile["rows"] if row["line"] is not None and (row["cuda_us"] or 0) > 0}
    layouts = {case["name"]: [{key: arg[key] for key in ("shape", "stride", "dtype") if key in arg} for arg in case["args"]]
               for case in inputs["scenarios"] if case["name"] not in holdouts}
    return (frozen["facts"] if frozen else dict(list(facts.items())[:32])), layouts


def revision_feedback(previous, choices, layouts, journal):
    feedback = []
    for trial, choice in zip(previous, choices, strict=True):
        audit = choice["audit"]
        rejection = audit.get("detail") or audit.get("reason")
        edit = choice["proposal"]
        if rejection:
            # Rejected replies retain their proposed range in the same call journal.
            call = next(call for call in journal.records() if call["turn"] == audit["turn"] and call["role"] == "planner")
            try:
                edit = json.loads(call.get("raw_reply", ""))
            except json.JSONDecodeError:
                pass
        perf = {name: paired_facts(row) for name, row in trial["measurements"].items() if name in layouts}
        row = {"proposal": choice["proposal"], "rejection": rejection,
               "correctness": {name: check for name, check in trial["correctness"].items() if name in layouts},
               "performance": perf}
        if isinstance(edit, dict) and all(type(edit.get(key)) is int for key in ("start_line", "end_line")):
            row["edit_lines"] = [edit["start_line"], edit["end_line"]]
        if perf:
            row["timing_scope"] = ("Whole entry, CUDA Events in milliseconds per call, averaged within each block. "
                                   "Positive paired delta is baseline minus candidate. Profiling, validation and input setup are outside timing.")
        feedback.append(row)
    return feedback


def proposal_decision(output):
    if not output:
        return None, None
    if "keep_original" in output:
        return None, output["keep_original"]
    return {key: value for key, value in output.items() if key != "execution_fact_ids"}, None


def validate_edit(source, code, proposal, target):
    if target and not set(proposal["fact_ids"]).intersection(target["evidence"]):
        raise ValueError("cite a hotspot in the selected graph region")
    if target and not any(proposal["start_line"] <= line <= proposal["end_line"] for line in target["lines"]):
        raise ValueError("edit misses the selected graph region")

    def precision(text):
        return Counter(ast.dump(n) for n in ast.walk(ast.parse(text)) if isinstance(n, ast.Call)
                       and (isinstance(n.func, ast.Attribute) and n.func.attr in CASTS | {"double", "type_as"}
                            or any(k.arg == "dtype" for k in n.keywords)))

    if precision(source) != precision(code):
        raise ValueError("preserve explicit casts and reduction precision")
    replacement = ast.parse(dedent(proposal["replacement"]))
    constants = set()
    for stmt in replacement.body:
        reads = {node.id for node in ast.walk(stmt.value) if isinstance(node, ast.Name)} - constants - {"torch"}
        if isinstance(stmt, ast.Assign):
            if reads:
                constants.discard(stmt.targets[0].id)
            else:
                constants.add(stmt.targets[0].id)
        elif not reads:
            raise ValueError("result must depend on a local tensor")
    for n in ast.walk(replacement):
        if isinstance(n, ast.keyword) and (n.arg in (None, "inplace") or
                n.arg == "out" and not (isinstance(n.value, ast.Constant) and n.value.value is None)):
            raise ValueError("no keyword expansion, inplace or output writes")


def proposal_request(source, entry, goal, facts, layouts, feedback, strategy, guidance,
                     opportunities=(), revision=True, execution=None, execution_refs=None):
    target = guidance["region"] if guidance else None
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
    if guidance:
        payload.update({k:v for k,v in guidance.items() if k not in ("region", "known")})
        payload["graph_regions"] = [target] if target else []
        prompt += (" Target the supplied graph region if present. Cite a measured hotspot inside it. "
                   "Preserve casts, storage independence and external consumers. No output writes. "
                   "Only change complete entry statements. Attribute trace cost separately from latency.")
    elif opportunities:
        payload["graph_regions"] = [{k: item[k] for k in ("id","lines","activity_us_per_call","logical_bytes",
                                    "evidence","confidence","constraints")} for item in opportunities]
        prompt += " Graph regions are hypotheses. Use visible hotspot IDs for citations, not graph IDs."
    if strategy == "contextual":
        tree, function = parse_entry(source, entry)
        payload["parameter_order"] = [arg.arg for arg in (*function.args.posonlyargs, *function.args.args)]
        values = local_names(function) | assigned_names(function.body)
        payload["entry_flow"] = [{"lines": [stmt.lineno, stmt.end_lineno], "defines": sorted(assigned_names((stmt,))),
                                  "reads": sorted({node.id for node in ast.walk(stmt)
                                                   if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)} & values)}
                                 for stmt in function.body]
        payload["retained_helpers"] = [{"definition_lines": [definition.lineno, definition.end_lineno],
                                        "existing_calls": [{"line": call.lineno, "expression": ast.unparse(call)} for call in calls]}
                                       for definition, calls in retained_helpers(tree, function).values()]
        prompt += (" Follow entry_flow and source_lines to track each value across the changed range, including values read later. "
                   "Preserve the operands and axes of reductions, dtype conversions, broadcast dimensions, and output layout. "
                   "In hypothesis briefly name the preserved computation relationship and how the patch saves work. "
                   "You may keep an existing helper call exactly as listed in retained_helpers when its line is in the changed range. "
                   f"Leave the helper definition untouched. {DIV_CONTRACT}")
    if payload.get("visible_feedback"):
        prompt += (" Use visible_feedback from any candidate origin. Identify the specific failed contract to repair or "
                   "the additional work avoided in hypothesis. Measured deltas are untraced baseline minus candidate ms. "
                   "Trace signatures are diagnostics only. Always edit the ORIGINAL and do not repeat an earlier AST.")
    if feedback:
        prompt += (" Revise the previous attempt using only the supplied visible evidence. "
                   "For a rejected edit, address its line range and the reported syntax or operation restriction. "
                   "For a correctness failure, repair the reported dtype, layout or value mismatch and trace the producing values, "
                   "reduction axes and broadcasting. For inconclusive performance, compare paired deltas with the A/A threshold "
                   "over the whole entry. Identify the specific calculation, materialization or conversion removed by the new edit. "
                   "Do not repeat the earlier applied code or just rename intermediates.")
    if revision:
        prompt += (' If the evidence does not support a better edit, reply with {"keep_original":"reason","fact_ids":["visible hotspot ID"]}.')
    if execution:
        payload["visible_execution"] = {"scope": execution["scope"], "facts": execution_refs}
        prompt += (" Ground any revision or keep_original decision in visible_execution. Add execution_fact_ids with exact IDs "
                   "from those facts. Identify the concrete changed computation, copy, conversion, or memory access. "
                   "An operator spelling change alone does not change eager execution.")
    if guidance:
        payload["hotspots"] = [{k: r[k] for k in ("id", "operator", "line", "cuda_us", "calls")} for r in facts.values()]
    return prompt, payload


def context_record(payload):
    data = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def propose(source, entry, goal, previous, choices, slot, plan, facts, layouts, journal, model, turn, backend, *, execution=None, opportunities=(), guidance=None):
    frozen = plan["frozen"]
    strategy = plan.get("strategy", "legacy")
    action = {"candidate_id": slot, "reason": "sealed_proposal_replay" if frozen else "model_proposal",
              "changed_order": False, "audit": None, "proposal": frozen["proposal"] if frozen else None}
    if frozen:
        return action
    feedback = revision_feedback(previous, choices, layouts, journal)
    previous_code = {trial["candidate_sha256"] for trial in previous}
    execution_refs = execution_facts(execution) if execution else {}
    revision = execution is not None or plan.get("revision_seed") or guidance is not None
    target = guidance["region"] if guidance else None

    def validate(value):
        if revision and isinstance(value, dict):
            refs = value.get("execution_fact_ids", [])
            if (not isinstance(refs, list) or not all(isinstance(ref, str) and ref in execution_refs for ref in refs)
                    or bool(refs) != bool(execution_refs)):
                raise ValueError("cite actual execution fact IDs when execution evidence is supplied")
            if "keep_original" in value:
                reason, citations = value["keep_original"], value.get("fact_ids")
                if (set(value) - {"keep_original", "fact_ids", "execution_fact_ids"} or
                        not isinstance(reason, str) or not reason.strip() or len(reason) > 500 or
                        not isinstance(citations, list) or not citations or
                        not all(isinstance(ref, str) and ref in facts for ref in citations)):
                    raise ValueError("keep_original requires a concise reason and original hotspot IDs")
                if target and not set(citations).intersection(target["evidence"]):
                    raise ValueError("keep_original must cite a target hotspot")
                return value
            value_for_patch, _ = proposal_decision(value)
        else:
            value_for_patch = value
        code = apply_proposal(source, entry, value_for_patch, facts, strategy=strategy)
        if guidance:
            validate_edit(source, code, value_for_patch, target)
            if ast_id(code) in {ast_id(source), *guidance["known"]}:
                raise ValueError("duplicate AST of original or another candidate")
        elif hashlib.sha256(code.encode()).hexdigest() in previous_code:
            raise ValueError("revision repeated the previous proposal")
        return value

    prompt, payload = proposal_request(source, entry, goal, facts, layouts, feedback, strategy, guidance,
                                       opportunities, revision, execution, execution_refs)
    if feedback:
        action["revision_feedback"] = feedback
    if model.get("visible_only"):
        action["input_scope"] = sorted(layouts)
    if guidance:
        action["opportunities"] = [target["id"]] if target else []
        action["context"] = context_record(payload)
        if action["context"]["bytes"] > CONTEXT_LIMIT:
            action.update(reason="context_limit", keep_original=CONTEXT_REJECTION)
            return action
    action["audit"] = audit_call(journal, turn, "planner", model, prompt, payload, validate, backend=backend)
    action["proposal"], keep = proposal_decision(action["audit"].get("output"))
    if keep:
        action.update(reason="model_keep_original", keep_original=keep)
    return action
