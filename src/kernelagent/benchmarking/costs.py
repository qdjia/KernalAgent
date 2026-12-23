import math
import os
from decimal import Decimal
from pathlib import Path
from kernelagent.analysis.graph import valid_time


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


def economics(checks, measurements, expected, *, legacy=False):
    costs = {}
    for name, result in measurements.items():
        info = checks[name]["execution"]
        base, candidate = result["baseline_ms"], result["candidate_ms"]
        if not legacy:
            costs[name] = estimate(base, candidate, expected, eager_first=base, compiled_first=info.get("first_ms"),
                                   wrapper=info.get("wrapper_ms"))
            continue
        extra = info["wrapper_ms"] + info["first_ms"]
        saving = base - candidate
        costs[name] = dict(extra_ms=extra, break_even_calls=math.ceil(extra / saving) if saving > 0 else None,
                           baseline_total_ms=expected * base if expected else None,
                           candidate_total_ms=extra + expected * candidate if expected else None)
    return costs


def research_break_even(summary):
    """Equal calls per shape. Search wall time already includes search-side JIT and pairs."""
    wall = summary["search_wall_ms"]
    fresh = summary.get("deployment", {}).get("fresh_process")
    if wall is None or not fresh or "estimate" not in fresh:
        return None
    if summary.get("contract", 0) >= 13 and fresh["scope"] != "same_cache_estimate":
        return None
    model = fresh["estimate"]
    if model["break_even_calls"] is None:
        return None
    rows = fresh["observed"]["rows"].values()
    margin = sum(row["remaining"]["eager_ms"] - row["remaining"]["compiled_ms"] for row in rows) / (CALLS - 1)
    return max(1, math.ceil((wall + model["extra_ms"]) / margin)) if margin > 0 else None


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
    kernel = spec.get("symbol")
    if (not isinstance(rows, dict) or not isinstance(caches, dict) or not isinstance(hits, list)
            or record["runtime"] != spec["runtime"] or record["environment"] != spec["environment"]
            or list(rows) != spec["scenarios"] or type(record["calls"]) is not int or record["calls"] != CALLS
            or not valid_time(wrapper) or set(caches) != set(CACHES)
            or not set(caches.values()) <= {"unknown", "populated", "empty"}
            or type(record["graphs"]) is not int or not 1 <= record["graphs"] <= len(rows)
            or record.get("symbol") != kernel or len(hits) != (0 if kernel else record["graphs"])
            or any(type(hit) is not bool for hit in hits)):
        raise ValueError("deployment environment or graph count differs")
    validated = contract >= 9 or "sampled" in record
    if validated and set(record) - ({"symbol"} if kernel else set()) != {"runtime", "environment", "caches", "calls", "sampled", "wrapper_ms",
                                     "cache_hits", "graphs", "rows"}:
        raise ValueError("unexpected deployment fields")
    fields = {"inputs", "first", "remaining", "dispatches", "validation"}
    if "binaries" in spec:
        fields.add("binary")
    for name, row in rows.items():
        if validated:
            validation = row["validation"]
            if (set(row) != fields
                    or "binaries" in spec and row.get("binary") != spec["binaries"][name]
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
