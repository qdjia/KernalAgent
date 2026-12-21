"""Bounded deployment check in a new interpreter, without a compiler probe."""

import json
import math
import os
import subprocess
import sys
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import ModuleType

from .source_graph import valid_time
from .source_runtime import OutputMismatch, checked_call, compare_result, inputs_for, load_entry

CALLS = 100
SAMPLED = (1, 2, CALLS // 2, CALLS)
CACHES = ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR")


def cache_state():
    states = {}
    for key in CACHES:
        if key not in os.environ:
            states[key] = "unknown"
        else:
            path = Path(os.environ[key])
            states[key] = "populated" if path.is_dir() and any(path.iterdir()) else "empty"
    return states


def finite_number(token):
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("non-finite worker reply")
    return value


def isolated(action, request, *, plan=None):
    """Only the atomic reply file is a protocol channel, including for native compilers."""
    with TemporaryDirectory(prefix="ka-") as temp:
        reply = Path(temp) / "reply.json"
        try:
            child = subprocess.run([sys.executable, "-m", "kernalagent.source_deployment", action, str(reply)],
                                   input=json.dumps(request).encode(), stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, timeout=180)
        except subprocess.TimeoutExpired:
            return dict(failure="timeout")
        if child.returncode:
            return dict(failure="child_error", exit_code=child.returncode)
        try:
            result = json.loads(reply.read_bytes(), parse_float=finite_number, parse_constant=finite_number)
            validate_reply(action, request, result, plan)
        except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError, RecursionError):
            return dict(failure="invalid_response")
        return result


def validate_reply(action, request, result, plan):
    from .source_backend import unavailable, validate_preparation
    from .source_search import verify_check

    if not isinstance(result, dict):
        raise ValueError("invalid worker envelope")
    if "failure" in result:
        if (result["failure"] not in {"child_error", "timeout", "invalid_response", "unavailable", "toolchain",
                                      "semantic", "execution", "input_mismatch", "environment_mismatch",
                                      "validation", "no_recommendation", "insufficient"}
                or result.keys() - {"failure", "exit_code", "scenario", "kind", "detail", "position", "stage",
                                    "graphs", "dispatches", "winerror"}):
            raise ValueError("conflicting worker status")
        return
    if action == "probe":
        if result.keys() - {"environment", "device", "driver", "initial_cache", "caches", "check"}:
            raise ValueError("unexpected probe fields")
        check = result["check"]
        if not isinstance(check, dict) or type(check["passed"]) is not bool or "failure" in check:
            raise ValueError("invalid probe status")
        if not check["passed"]:
            execution = check.get("execution", {})
            if (not isinstance(check.get("kind"), str) or not check["kind"] or not check.get("reason")
                    or not isinstance(execution, dict) or execution.get("actual")):
                raise ValueError("invalid failed probe")
            return
        env = result["environment"]
        if (env["cuda"] is not True or env["compile_api"] is not True or not isinstance(env["backends"], list)
                or not isinstance(env["triton"], dict) or unavailable(env) or not isinstance(result["device"], str)
                or not result["device"]):
            raise ValueError("missing probe capabilities")
        validate_preparation(check, "probe", case=dict(args=[{}, {}]))
        verify_check({}, check, dict(rtol=1e-5, atol=1e-6))
    elif action == "measure":
        cases = request["settings"]["scenarios"]
        names = [c["name"] for c in cases]
        if plan is None:
            if not isinstance(result["environment"], dict) or not isinstance(result["runtime"], dict):
                raise ValueError("missing deployment capabilities")
            digests = {c["name"]: inputs_for(c, "cpu")[1] for c in cases}
            plan = result
        else:
            digests = plan["input_digests"]
        spec = dict(scenarios=names, runtime=plan["runtime"], environment=plan["environment"], expected_calls=None)
        assessment(result, spec, digests)
    elif action == "rebuild":
        from .pair import fingerprint
        from .source_runtime import validation_case
        from .source_task import load_object, open_source_evidence

        if set(result) != {"run_id", "deployment", "checks", "fresh_process"}:
            raise ValueError("unexpected rebuild fields")
        with open_source_evidence(Path(request["archive"])) as (folder, proof):
            summary = load_object(folder / "summary.json")
            plan = load_object(folder / "plan.json")["result"]
        spec = summary["deployment"]
        settings = summary["inputs"]
        cases = [*settings["scenarios"], settings["final"]]
        if (result["run_id"] != proof["run_id"] or result["deployment"] != spec["candidate_id"]
                or not isinstance(result["checks"], dict)
                or set(result["checks"]) != {c["name"] for c in cases}):
            raise ValueError("rebuild identity differs")
        for case in cases:
            name = case["name"]
            check = result["checks"][name]
            if check["passed"] is not True:
                raise ValueError("failed rebuild")
            validate_preparation(check, fingerprint([spec, plan["input_digests"][name]]), case=validation_case(plan, case))
            verify_check(case, check, settings)
        fresh = result["fresh_process"]
        if "failure" in fresh["observed"] or fresh != assessment(fresh["observed"], spec, plan["input_digests"]):
            raise ValueError("invalid rebuild deployment")


def launch(folder, entry, settings, *, candidate=None, plan=None):
    # The parent alone uses the frozen plan. Never pass Final to the deployment workload.
    return isolated("measure", dict(original=str((folder / "original.py").resolve()),
                    candidate=str((candidate or folder / "candidate.py").resolve()), entry=entry,
                    settings={k: settings[k] for k in ("scenarios", "rtol", "atol")}), plan=plan)


def measure(original, candidate, entry, settings):
    import torch
    from .source_backend import Compiled, environment
    from .source_task import sysinfo

    if not torch.cuda.is_available():
        return dict(failure="unavailable", kind="no_cuda", stage="setup")
    runtime = sysinfo()
    caches = cache_state()
    base, candidate = [load_entry(p.read_bytes().decode(), p, entry)
                       for p in (Path(original), Path(candidate))]
    module = sys.modules[candidate.__module__] = ModuleType(candidate.__module__)
    module.__dict__.update(candidate.__globals__)

    def timed(fn, args, positions):
        def batch(*values):
            nonlocal elapsed
            sampled = []
            torch.cuda.synchronize()
            start = perf_counter()
            for i in range(positions[0], positions[-1] + 1):
                output = fn(*values)
                if i in positions:
                    sampled.append(output)
            torch.cuda.synchronize()
            elapsed = (perf_counter() - start) * 1000
            return sampled

        elapsed = 0
        # A joint snapshot also checks storage reuse across retained outputs.
        result = checked_call(batch, args)
        return elapsed, result[1]

    rows = {}
    stage, label, position = "wrapper", None, None
    try:
        with torch.no_grad():
            torch.cuda.synchronize()
            start = perf_counter()
            compiled = Compiled(candidate)
            wrapper = (perf_counter() - start) * 1000
            for case in settings["scenarios"]:
                label, stage, position = case["name"], "inputs", None
                args, digests = inputs_for(case)
                row = rows[label] = dict(inputs=digests)
                before = compiled.calls
                graphs = compiled.graphs
                for name, positions in (("first", SAMPLED[:1]), ("remaining", SAMPLED[1:])):
                    position = None
                    stage = "eager_" + name
                    eager, references = timed(base, args, positions)
                    stage = "compiled_" + name
                    actual, outputs = timed(compiled.fn, args, positions)
                    errors = []
                    for position, reference, output in zip(positions, references, outputs, strict=True):
                        errors.append(compare_result(reference, output, settings)["max_abs_error"])
                    row[name] = dict(eager_ms=eager, compiled_ms=actual, error=max(errors))
                    del references, outputs, reference, output
                    if name == "first":
                        if compiled.graphs - graphs not in (0, 1):
                            return dict(failure="execution", kind="recompiled", stage=stage, scenario=label)
                        graphs = compiled.graphs
                row["dispatches"] = compiled.calls - before
                if row["dispatches"] != CALLS or compiled.graphs != graphs or not 1 <= graphs <= len(rows):
                    return dict(failure="execution", kind="dispatch", stage=stage, scenario=label,
                                graphs=compiled.graphs, dispatches=row["dispatches"])
            del args

            # Separate sequence after ALL measured specializations. No validation
            # calls or synchronizations enter the deployment cost estimate.
            stage = "continuous"
            for case in settings["scenarios"]:
                label = case["name"]
                start = perf_counter()
                args, digests = inputs_for(case)
                if digests != rows[label]["inputs"]:
                    return dict(failure="execution", kind="input_mismatch", stage=stage, scenario=label)
                reference = checked_call(base, args)
                before = compiled.calls
                maximum = 0.0
                for position in range(1, CALLS + 1):
                    output = checked_call(compiled.fn, args)
                    maximum = max(maximum, compare_result(reference, output, settings)["max_abs_error"])
                count = compiled.calls - before
                if count != CALLS or compiled.graphs != graphs:
                    return dict(failure="execution", kind="dispatch", stage=stage, scenario=label,
                                graphs=compiled.graphs, dispatches=count)
                rows[label]["validation"] = dict(calls=count, max_abs_error=maximum,
                                                  elapsed_ms=(perf_counter() - start) * 1000)
    except OutputMismatch as exc:
        result = dict(failure="semantic", kind=exc.kind, stage=stage, scenario=label, position=position)
        if exc.kind == "numeric":
            result["detail"] = str(exc)[:300]
        return result
    except (ImportError, OSError) as exc:
        return dict(failure="toolchain", kind=type(exc).__name__, winerror=getattr(exc, "winerror", None),
                    stage=stage, scenario=label)
    except RuntimeError as exc:
        return dict(failure="execution", kind=type(exc).__name__, stage=stage, scenario=label)
    return dict(runtime=runtime, environment=environment(), caches=caches, calls=CALLS, sampled=list(SAMPLED),
                wrapper_ms=wrapper, cache_hits=compiled.cached, graphs=compiled.graphs, rows=rows)


def estimate(base, candidate, expected, *, eager_first, compiled_first, wrapper):
    """One first call and N-1 steady calls. A tie is not a saving."""
    if not all(map(valid_time, (base, candidate, eager_first, compiled_first, wrapper))):
        return None
    b, c, first_b, first_c, setup = map(lambda x: Decimal(str(x)),
                                        (base, candidate, eager_first, compiled_first, wrapper))
    margin = b - c
    offset = setup + first_c - first_b + margin
    ratio = offset / margin if margin > 0 else None
    return dict(extra_ms=float(offset),
                break_even_calls=max(1, math.ceil(ratio)) if ratio is not None else None,
                profitable_calls=max(1, math.floor(ratio)+1) if ratio is not None else None,
                baseline_total_ms=float(first_b + (expected-1)*b) if expected else None,
                candidate_total_ms=float(setup + first_c + (expected-1)*c) if expected else None)


def assessment(record, spec, digests, *, contract=9):
    if not isinstance(record, dict):
        raise ValueError("missing deployment evidence")
    if "failure" in record:
        failure = record["failure"]
        if failure == "child_error":
            code = record.get("exit_code")
            if type(code) is not int or not code:
                raise ValueError("invalid deployment exit code")
        elif failure not in ("timeout", "invalid_response", "semantic", "execution", "toolchain", "unavailable", "insufficient"):
            raise ValueError("unknown deployment failure")
        if contract == 7 and record not in (dict(failure="timeout"), dict(failure="child_error", exit_code=record.get("exit_code"))):
            raise ValueError("unknown legacy failure")
        unavailable = record == dict(failure="unavailable", kind="no_cuda", stage="setup")
        return dict(observed=record, scope="initialized_only" if contract == 7 or unavailable else "rejected")
    rows = record["rows"]
    caches = record["caches"]
    wrapper = record["wrapper_ms"]
    hits = record["cache_hits"]
    if (not isinstance(rows, dict) or not isinstance(caches, dict) or not isinstance(hits, list)
            or record["runtime"] != spec["runtime"] or record["environment"] != spec["environment"]
            or list(rows) != spec["scenarios"] or type(record["calls"]) is not int or record["calls"] != CALLS
            or not valid_time(wrapper) or set(caches) != set(CACHES)
            or not set(caches.values()) <= {"unknown", "populated", "empty"}
            or type(record["graphs"]) is not int or not 1 <= record["graphs"] == len(hits) <= len(rows)
            or any(type(hit) is not bool for hit in hits)):
        raise ValueError("deployment environment or graph count differs")
    validated = contract >= 9 or "sampled" in record
    if validated and set(record) != {"runtime", "environment", "caches", "calls", "sampled", "wrapper_ms",
                                     "cache_hits", "graphs", "rows"}:
        raise ValueError("unexpected deployment fields")
    for name, row in rows.items():
        if validated:
            validation = row["validation"]
            if (set(row) != {"inputs", "first", "remaining", "dispatches", "validation"}
                    or set(validation) != {"calls", "max_abs_error", "elapsed_ms"}
                    or any(set(row[k]) != {"eager_ms", "compiled_ms", "error"} for k in ("first", "remaining"))
                    or record["sampled"] != list(SAMPLED) or any(type(i) is not int for i in record["sampled"])
                    or type(validation["calls"]) is not int or validation["calls"] != CALLS
                    or not valid_time(validation["max_abs_error"]) or not valid_time(validation["elapsed_ms"])):
                raise ValueError("incomplete deployment output validation")
        if (type(row["dispatches"]) is not int or row["dispatches"] != CALLS or row["inputs"] != digests[name]
                or not all(valid_time(row[batch][key]) for batch in ("first", "remaining")
                           for key in ("eager_ms", "compiled_ms", "error"))):
            raise ValueError("deployment inputs, dispatches or measurements differ")
    # Equal calls per specialization. One wrapper and one first call per shape.
    initial, tail = [[sum(r[phase][arm] for r in rows.values()) for arm in ("eager_ms","compiled_ms")]
                     for phase in ("first","remaining")]
    n = spec["expected_calls"]
    model = estimate(*(t/(CALLS-1) for t in tail), n, eager_first=initial[0],
                     compiled_first=initial[1], wrapper=wrapper)
    positive = (n and model["profitable_calls"] and n >= model["profitable_calls"]
                and "unknown" not in caches.values())
    return dict(observed=record, eager_ms=initial[0]+tail[0], compiled_ms=wrapper+initial[1]+tail[1],
                estimate=model, scope="same_cache_estimate" if positive else "initialized_only")


if __name__ == "__main__":
    from .experiment import save_result
    from .source_backend import diagnostics, rebuild

    action, path = sys.argv[1:]
    request = json.load(sys.stdin)
    if action == "measure":
        result = measure(**request)
    elif action == "probe":
        result = diagnostics()
    elif action == "rebuild":
        result = rebuild(Path(request["archive"]))
    save_result(Path(path), result)
