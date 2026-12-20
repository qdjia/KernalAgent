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


def isolated(action, request):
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
            result = json.loads(reply.read_bytes())
        except (FileNotFoundError, UnicodeError, json.JSONDecodeError):
            return dict(failure="invalid_response")
        if not isinstance(result, dict):
            return dict(failure="invalid_response")
        if "failure" in result:
            return result
        if action == "probe" and (not isinstance(result.get("check"), dict)
                                  or type(result["check"].get("passed")) is not bool):
            return dict(failure="invalid_response")
        if action == "rebuild" and not result.get("checks"):
            return dict(failure="invalid_response")
        if action == "measure":
            required = {"runtime", "environment", "calls", "caches", "graphs", "cache_hits", "wrapper_ms", "rows"}
            if not required <= result.keys() or not isinstance(result["rows"], dict):
                return dict(failure="invalid_response")
            if list(result["rows"]) != [case["name"] for case in request["settings"]["scenarios"]]:
                return dict(failure="insufficient", kind="scenario_coverage")
            for row in result["rows"].values():
                if (not isinstance(row, dict) or not {"inputs", "dispatches"} <= row.keys()
                        or any(not isinstance(row.get(k), dict) or
                               not {"eager_ms", "compiled_ms", "error"} <= row[k].keys()
                               for k in ("first", "remaining"))):
                    return dict(failure="invalid_response")
        return result


def launch(folder, entry, settings, *, candidate=None):
    # Never pass Final to the deployment workload.
    return isolated("measure", dict(original=str((folder / "original.py").resolve()),
                    candidate=str((candidate or folder / "candidate.py").resolve()), entry=entry,
                    settings={k: settings[k] for k in ("scenarios", "rtol", "atol")}))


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

    def timed(fn, args, count):
        def batch(*values):
            nonlocal elapsed
            torch.cuda.synchronize()
            start = perf_counter()
            for _ in range(count):
                output = fn(*values)
            torch.cuda.synchronize()
            elapsed = (perf_counter() - start) * 1000
            return output

        elapsed = 0
        result = checked_call(batch, args)
        return elapsed, result

    rows = {}
    stage, label = "wrapper", None
    try:
        with torch.no_grad():
            torch.cuda.synchronize()
            start = perf_counter()
            compiled = Compiled(candidate)
            wrapper = (perf_counter() - start) * 1000
            for case in settings["scenarios"]:
                label, stage = case["name"], "inputs"
                args, digests = inputs_for(case)
                row = rows[label] = dict(inputs=digests)
                before = compiled.calls
                for name, count in (("first", 1), ("remaining", CALLS-1)):
                    stage = "eager_" + name
                    eager, reference = timed(base, args, count)
                    stage = "compiled_" + name
                    actual, result = timed(compiled.fn, args, count)
                    check = compare_result(reference, result, settings)
                    row[name] = dict(eager_ms=eager, compiled_ms=actual, error=check["max_abs_error"])
                row["dispatches"] = compiled.calls - before
                if row["dispatches"] != CALLS or not 1 <= compiled.graphs <= len(rows):
                    return dict(failure="execution", kind="dispatch", stage=stage, scenario=label,
                                graphs=compiled.graphs, dispatches=row["dispatches"])
    except OutputMismatch as exc:
        result = dict(failure="semantic", kind=exc.kind, stage=stage, scenario=label)
        if exc.kind == "numeric":
            result["detail"] = str(exc)[:300]
        return result
    except (ImportError, OSError) as exc:
        return dict(failure="toolchain", kind=type(exc).__name__, winerror=getattr(exc, "winerror", None),
                    stage=stage, scenario=label)
    except RuntimeError as exc:
        return dict(failure="execution", kind=type(exc).__name__, stage=stage, scenario=label)
    return dict(runtime=runtime, environment=environment(), caches=caches, calls=CALLS,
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


def assessment(record, spec, digests, *, legacy=False):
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
        if legacy and record not in (dict(failure="timeout"), dict(failure="child_error", exit_code=record.get("exit_code"))):
            raise ValueError("unknown legacy failure")
        unavailable = record == dict(failure="unavailable", kind="no_cuda", stage="setup")
        return dict(observed=record, scope="initialized_only" if legacy or unavailable else "rejected")
    rows = record["rows"]
    caches = record["caches"]
    wrapper = record["wrapper_ms"]
    hits = record["cache_hits"]
    if (record["runtime"] != spec["runtime"] or record["environment"] != spec["environment"]
            or list(rows) != spec["scenarios"] or record["calls"] != CALLS
            or not valid_time(wrapper) or set(caches) != set(CACHES)
            or not set(caches.values()) <= {"unknown", "populated", "empty"}
            or type(record["graphs"]) is not int or not 1 <= record["graphs"] == len(hits) <= len(rows)
            or any(type(hit) is not bool for hit in hits)):
        raise ValueError("deployment environment or graph count differs")
    for name, row in rows.items():
        if (row["dispatches"] != CALLS or row["inputs"] != digests[name]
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
