from collections import Counter
from hashlib import sha256 as digest
from time import perf_counter
from kernalagent.analysis.graph import valid_time, validate_activities, validate_scope
from kernalagent.benchmarking.pair import fingerprint
from kernalagent.evidence.portfolio import sha256
from kernalagent.runtime.inputs import execution_totals, load_entry, materialize_cases, profile_entry


REPEATS = 3
COPY_OPS = {"aten._to_copy", "aten.copy_", "aten.clone", "aten.contiguous"}
SCOPE = ("Profiler observation over three calls. Kernel count and summed kernel activity are separate. "
         "Distinct output storage is observed against that dispatch's inputs; it does not measure allocation or memory traffic. "
         "Use the untraced A/A and A/B evidence for timing conclusions.")


def execution_comparison(paths, entry, settings, raw, holdouts):
    started = perf_counter()
    visible = {case["name"] for case in settings["scenarios"]} - set(holdouts)
    selected = {**settings, "scenarios": [case for case in settings["scenarios"] if case["name"] in visible]}
    raw = {**raw, "scenarios": [case for case in raw["scenarios"] if case["name"] in visible]}
    cases, _ = materialize_cases(selected, raw, include_references=False)
    programs = {role: path.read_bytes().decode("utf-8") for role, path in paths.items()}
    functions = {role: load_entry(code, paths[role], entry) for role, code in programs.items()}
    scenes = {}
    for case, inputs, digests in cases:
        roles = {}
        for role, fn in functions.items():
            path = paths[role]
            lines = programs[role].splitlines()
            trace = profile_entry(fn, path, inputs, execution=True, repeats=REPEATS)
            totals = trace["execution"]
            calls = totals.pop("invocations")
            for invocation in calls:
                for row in invocation:
                    row["expression"] = lines[row["line"] - 1].strip() if row["line"] else None
            hashes = [fingerprint(rows) for rows in calls]
            stable = len(set(hashes)) == 1
            roles[role] = {"sha256": sha256(path), "repeats": trace["repeats"], "limitation": trace["limitation"],
                           "activities": trace["activities"], "rows": trace["rows"], "call_hashes": hashes,
                           "sequence": calls[0] if stable else [],
                           "dispatch_count": sum(map(len, calls)), **totals}
            if not stable:
                roles[role]["variable_calls"] = calls
        scenes[case["name"]] = {"input_sha256": digests, **roles}
    return {"protocol": 2, "entry": entry, "scope": SCOPE, "scenarios": scenes,
            "trace_wall_ms": (perf_counter() - started) * 1000}


def validate_execution(trace, entry, visible, baseline, candidate, *, legacy=False):
    """Check sealed evidence before using it in a search, including replay."""
    if not isinstance(trace, dict):
        raise ValueError("missing execution trace")
    version = trace.get("protocol")
    if (not (legacy and version is None or version == 2 and trace["entry"] == entry)
            or trace["scope"] != SCOPE or not valid_time(trace["trace_wall_ms"])
            or trace["scenarios"].keys() != visible.keys()):
        raise ValueError("execution trace protocol, entry, scope or visible scenes differ")
    for name, scene in trace["scenarios"].items():
        if scene["input_sha256"] != visible[name]:
            raise ValueError(f"execution trace {name}: input_sha256 differs")
        for role, code in (("baseline", baseline), ("candidate", candidate)):
            row = scene[role]
            prefix = f"execution trace {name}/{role}: "
            if row["sha256"] != digest(code.encode()).hexdigest():
                raise ValueError(prefix + "source sha256 differs")
            if type(row["repeats"]) is not int or row["repeats"] != REPEATS:
                raise ValueError(prefix + "repeats differ")
            lines = code.splitlines()
            sequence = row["sequence"]
            calls = row.get("variable_calls", [sequence] * REPEATS)
            if len(calls) != REPEATS:
                raise ValueError(prefix + "invalid invocation count")
            dispatches = [op for call in calls for op in call]
            for op in dispatches:
                line = op["line"]
                if line is not None and (type(line) is not int or not 1 <= line <= len(lines)):
                    raise ValueError(prefix + "source line out of range")
                if op["expression"] != (lines[line - 1].strip() if line else None):
                    raise ValueError(prefix + "expression differs from source")
            if version:
                hashes = [fingerprint(call) for call in calls]
                variable = len(set(hashes)) > 1
                if (row["call_hashes"] != hashes or variable != ("variable_calls" in row)
                        or variable and sequence):
                    raise ValueError(prefix + "sequence differs from invocation hashes")
            elif "variable_calls" in row or "call_hashes" in row:
                raise ValueError(prefix + "missing invocation protocol")
            count = row["dispatch_count"]
            if type(count) is not int or count != len(dispatches):
                raise ValueError(prefix + "dispatch_count differs from sequence")
            events = row["activities"]
            validate_activities(events, prefix)
            for key, expected in execution_totals(events).items():
                if type(row[key]) is not type(expected) or row[key] != expected:
                    raise ValueError(prefix + key + " differs from GPU activities")
            scopes = Counter()
            for scope in row["rows"]:
                validate_scope(scope, events, row["limitation"], prefix)
                if type(scope["calls"]) is not int or scope["calls"] < 1:
                    raise ValueError(prefix + "invalid scope calls")
                scopes[scope["line"], scope["operator"]] += scope["calls"]
            # Kineto can omit scopes. Never infer missing GPU work from ATen counts.
            expected = Counter((op["line"], op["operator"]) for op in dispatches)
            if scopes - expected:
                raise ValueError(prefix + "dispatch scopes contradict sequence")


def execution_facts(comparison):
    facts = {}
    for name, scene in comparison["scenarios"].items():
        for role in ("baseline", "candidate"):
            trace = scene[role]
            prefix = f"execution/{name}/{role}"
            if "variable_calls" in trace:
                facts[f"{prefix}/limitation"] = "ATen invocations differed; execution feedback unavailable"
                continue
            facts[f"{prefix}/totals"] = {key: trace[key] for key in (
                "repeats", "dispatch_count", "kernel_count", "kernel_cuda_us", "device_copy_or_set_events")}
            facts[f"{prefix}/aten"] = [{"line": row["line"], "operator": row["operator"],
                                        "copy_op": row["operator"].rsplit(".", 1)[0] in COPY_OPS,
                                        "distinct_outputs": len(row["distinct_outputs"])}
                                       for row in trace["sequence"]]
    return facts


def execution_signature(trace):
    if "variable_calls" in trace or "call_hashes" in trace and not trace["activities"]:
        return None
    return ([(row["operator"].rsplit(".", 1)[0], row["distinct_outputs"]) for row in trace["sequence"]],
            trace["dispatch_count"], trace["kernel_count"], trace.get("kernel_names"), trace["device_copy_or_set_events"])


def same_execution(left, right):
    a, b = execution_signature(left), execution_signature(right)
    return None if a is None or b is None else a == b


def private_scenarios(plan):
    if "input_digests" in plan:
        return ["selection"]
    return (plan.get("proposal") or plan).get("holdouts", [])
