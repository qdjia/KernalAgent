"""Prepare synthetic inputs in the source worker; keep final validation outside search."""

import json
import math
import traceback
from pathlib import Path
from time import perf_counter

from kernalagent.agent.decision import CallJournal, audit_call
from kernalagent.benchmarking.experiment import load_object, save_result, save_text
from kernalagent.agent.model_api import model_settings
from kernalagent.benchmarking.pair import execution_lock, fingerprint
from kernalagent.evidence.portfolio import sha256
from kernalagent.analysis.inference import CAP, ROLES, analyze, check_concrete, infer
from kernalagent.runtime.inputs import checked_call, input_failure, inputs_for, load_entry, validate_inputs, validation_case, verify_materialized
from kernalagent.runtime.trials import cached, check_candidate, read_checkpoint, sysinfo


def advice(source, entry, goal, constraints, limit, journal, backend):
    def validate(reply):
        if (
            not isinstance(reply, dict)
            or set(reply) != {"constraints", "reason"}
            or not isinstance(reply["reason"], str)
        ):
            raise ValueError("expected constraints and reason")
        proposed = reply["constraints"]
        if not isinstance(proposed, dict) or not proposed:
            raise ValueError("missing parameter suggestions")
        merged = dict(constraints)
        for name, hint in proposed.items():
            prior = constraints.get(name, {})
            if not isinstance(hint, dict) or any(key in prior and prior[key] != value for key, value in hint.items()):
                raise ValueError(f"{name}: suggestion conflicts with explicit constraints")
            merged[name] = prior | hint
        try:
            analysis = infer(source, entry, merged, limit=limit)
            validate_inputs({"scenarios": [{"name": "probe", "seed": 0, "args": analysis["args"]}]}, source, entry)
        except MemoryError as error:
            raise ValueError(str(error)) from error
        return {"constraints": merged, "reason": reply["reason"][:300], "analysis": analysis}

    prompt = (
        'Return only {"constraints":{"argument":{"shape":[M,K],"dtype":"float32"}},"reason":"brief rationale"}. '
        "Use actual parameter names and positive integer sizes for a small PyTorch CUDA probe. "
        "Optional fields rank, dtype (float16, float32, bfloat16, bool), distribution (positive, nonzero, normal, probability) "
        "or scalar. No code. Respect explicit constraints and the goal."
    )
    return audit_call(
        journal,
        1,
        "planner",
        model_settings("planner", planner_calls=1, timeout=45),
        prompt,
        {"source": source, "entry": entry, "goal": goal, "constraints": constraints},
        validate,
        backend=backend,
    )


def output_meta(output):
    kind, value, *_ = output
    if kind == "tensor":
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    if kind == "dict":
        return {k: output_meta(v) for k, v in value.items()}
    if kind in ("tuple", "list"):
        return [output_meta(v) for v in value]
    return kind


def probe(function, path, case):
    import torch

    start = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    initial = torch.cuda.memory_allocated()
    row = {"case": case, "input_id": fingerprint(case)}
    try:
        args, digests = inputs_for(case)
        torch.cuda.synchronize()
        row.update(input_sha256=digests, build_ms=(perf_counter() - start) * 1000)
        result = checked_call(function, args)
        torch.cuda.synchronize()
        row.update(passed=True, output=output_meta(result))
    except (
        RuntimeError,
        ValueError,
        IndexError,
        TypeError,
        NameError,
        AttributeError,
        ArithmeticError,
        ImportError,
    ) as exc:
        line = next(
            (f.lineno for f in reversed(traceback.extract_tb(exc.__traceback__)) if f.filename == str(path)), None
        )
        kind = input_failure(exc)
        if kind == "execution":
            raise
        row.update(passed=False, category=kind, line=line, error=f"{type(exc).__name__}: {exc}"[:450])
    row.update(elapsed_ms=(perf_counter() - start) * 1000, peak_bytes=torch.cuda.max_memory_allocated() - initial)
    return row


def specification(source, entry, constraints, limit, adjust, seed):
    cases = []
    estimates = {}
    for name, scale in zip(ROLES, (64, 47, 3), strict=True):
        while True:
            try:
                solved = infer(source, entry, constraints, scale=scale, adjust=adjust, limit=limit)
                break
            except MemoryError:
                if scale == 1:
                    raise
                scale = max(1, scale // 2)
        estimates[name] = solved["estimated_bytes"]
        cases.append({"name": name, "args": solved["args"], "seed": seed + len(cases)})
    return {"final": cases.pop(), "scenarios": cases}, estimates


def commitments(settings):
    records = {}
    for case in [*settings["scenarios"], settings["final"]]:
        _, digests = inputs_for(case, "cpu")
        records[case["name"]] = digests
    if len({tuple(v) for v in records.values()}) != 3:
        raise ValueError("independent input values unavailable; supply a larger shape or a nonconstant domain")
    return records


def prepare(directory, job, path, inputs_path, *, backend=None):
    import torch

    directory.mkdir(parents=True, exist_ok=True)
    if sha256(path) != job["source_sha256"]:
        raise ValueError("source fingerprint changed")
    request = job["intake"]
    entry = job["entry"]
    source = path.read_bytes().decode("utf8")
    identity = fingerprint([job[k] for k in ("source_sha256", "entry", "goal", "intake")])
    progress = directory / "progress.json"
    frozen = directory / "intake.json"

    def build():
        start = perf_counter()
        save_result(progress, {"stage": "inferring_inputs", "entry": entry})

        def analyze_probe():
            limit = min(CAP, torch.cuda.mem_get_info()[0] // 4)
            user = request["constraints"]
            audit = None
            then = perf_counter()
            solved = infer(source, entry, user, limit=limit)
            solve_ms = (perf_counter() - then) * 1000
            constraints = user
            if request["assist"] and solved["assumptions"]:
                audit = advice(
                    source,
                    entry,
                    job["goal"],
                    user,
                    limit,
                    CallJournal(directory / "input.sqlite3", job["run_id"]),
                    backend,
                )
                if audit["status"] == "validated":
                    constraints = audit["output"]["constraints"]
                    solved = audit["output"].pop("analysis")
            return {
                "limit": limit,
                "runtime": sysinfo(),
                "audit": audit,
                "constraints": constraints,
                "analysis": solved,
                "solve_ms": solve_ms,
                "analysis_ms": (perf_counter() - start) * 1000,
            }

        analysis, _ = cached(directory / "analysis.json", identity, analyze_probe)
        constraints = analysis["constraints"]
        limit = analysis["limit"]
        solution = analysis["analysis"]
        attempts = []
        adjust = {}
        try:
            function = load_entry(source, path, entry)
        except ImportError as error:
            raise ValueError(f"dependency: {error}") from error
        for number in range(1, request["probes"] + 1):
            case = {"name": "probe", "seed": request["seed"], "args": solution["args"]}
            validate_inputs({"scenarios": [case]}, source, entry)
            if any(a["input_id"] == fingerprint(case) for a in attempts):
                raise ValueError("repair would repeat the same input")
            save_result(
                progress,
                {
                    "stage": "probing_inputs" if not attempts else "repairing_inputs",
                    "probe": number,
                    "attempts": attempts,
                },
            )
            row, _ = cached(
                directory / f"probe-{number}.json",
                fingerprint([identity, analysis, case]),
                lambda: probe(function, path, case),
            )
            attempts.append(row)
            if row["passed"]:
                break
            save_result(progress, {"stage": "probe_failed", "attempts": attempts})
            if row["category"] == "reshape" and solution["unresolved"] and number < request["probes"]:
                # A v1 task can be interrupted between the failed probe and its repair.
                solution = infer(source, entry, constraints, limit=limit)
                continue
            if row["category"] != "oom":
                raise ValueError(f"{row['category']} L{row['line']}: {row['error']}; no free input repair")
            if number == request["probes"]:
                raise ValueError(f"probe budget exhausted: {row['error']}")
            torch.cuda.empty_cache()
            adjust = {
                n: max(2, a["shape"][-1] // 2)
                for n, a in zip(solution["parameters"], case["args"])
                if "shape" in a and "shape" not in constraints.get(n, {})
            }
            if not adjust:
                raise ValueError(f"oom: {row['error']}; supply smaller input shapes")
            limit = min(limit, solution["estimated_bytes"])
            solution = infer(source, entry, constraints, adjust=adjust, limit=limit)
        spec, estimates = specification(source, entry, constraints, limit, adjust, request["seed"] + 1)
        settings = validate_inputs(spec, source, entry)
        return {
            **analysis,
            "request": request,
            "attempts": attempts,
            "adjusted_last_axes": adjust,
            "estimate": estimates,
            "spec": spec,
            "digests": commitments(settings),
            "prepare_ms": (perf_counter() - start) * 1000,
        }

    with execution_lock(Path.home() / ".kernalagent/gpu-benchmark.lock"), torch.no_grad():
        record, reused = cached(frozen, identity, build)
        if reused:
            # A pre-fix checkpoint may contain a valid probe but an impossible formal reshape.
            spec = record["spec"]
            for case in [*spec["scenarios"], spec["final"]]:
                issues = check_concrete(source, entry, record["analysis"]["parameters"], case["args"], record["limit"])
                if issues:
                    issue = issues[0]
                    raise ValueError(
                        f"frozen {case['name']} L{issue['line']} {issue['expression']}: "
                        f"requires a positive multiple of {issue['multiple']} elements"
                    )
        if record["runtime"] != sysinfo():
            raise ValueError("frozen input runtime changed")
    text = json.dumps(record["spec"], ensure_ascii=False, indent=2) + "\n"
    if not inputs_path.exists():
        save_text(inputs_path, text)
    elif inputs_path.read_bytes() != text.encode():
        raise ValueError("frozen input specification changed")
    save_result(progress, {"stage": "inputs_frozen", "attempts": record["attempts"]})
    return {**job, "inputs_sha256": sha256(inputs_path), "intake_sha256": fingerprint(record)}


def final_binding(context, winner, digests):
    return fingerprint([context, winner["candidate_id"], winner["candidate_sha256"], digests])


def final_validation(directory, context, winner, baseline, entry, settings, plan, *, recheck=False):
    digests = plan["input_digests"]["final"]
    if not winner:
        return {"status": "skipped_no_winner"}

    def evaluate():
        start = perf_counter()
        args, actual = inputs_for(settings["final"])
        verify_materialized(settings["final"], args, actual, digests)
        path = directory / winner["folder"] / "candidate.py"
        if sha256(path) != winner["candidate_sha256"]:
            raise ValueError("final candidate fingerprint differs")
        from kernalagent.runtime.triton import symbol
        kernel = symbol(winner["candidate_id"])
        candidate = load_entry(path.read_bytes().decode(), path, entry, kernel=kernel)
        if "economics" in winner:
            from kernalagent.runtime.inductor import prepare

            check, _ = prepare(baseline, candidate, args, dict(settings, case=validation_case(plan, settings["final"]),
                                                               kernel=kernel),
                               final_binding(context, winner, digests))
        else:
            try:
                check = check_candidate(baseline, candidate, args, settings)
            except (ValueError, RuntimeError, AssertionError, IndexError, TypeError) as exc:
                check = {"passed": False, "reason": str(exc)[:400]}
        return {
            "status": "passed" if check["passed"] else "failed",
            "candidate_id": winner["candidate_id"],
            "input_sha256": actual,
            "check": check,
            "elapsed_ms": (perf_counter() - start) * 1000,
        }

    result, reused = cached(directory / "check-final.json", final_binding(context, winner, digests), evaluate)
    if recheck and reused and result["status"] == "passed" and evaluate()["status"] != "passed":
        raise ValueError("legacy final check failed current correctness contract; start a new run")
    return result


def verify_intake(bundle, plan, summary, cases, context, winner):
    settings = summary["inputs"]
    digests = plan["input_digests"]
    if "intake_sha256" in plan:
        record = summary["intake"]
        identity = fingerprint([plan[k] for k in ("source_sha256", "entry", "goal")] + [record["request"]])
        source = (bundle / "original.py").read_bytes().decode()
        request = record["request"]
        audit = record["audit"]
        expected_constraints = (
            audit["output"]["constraints"] if audit and audit["status"] == "validated" else request["constraints"]
        )
        if (
            audit
            and not request["assist"]
            or record["constraints"] != expected_constraints
            or any(
                expected_constraints.get(k, {}).get(field) != value
                for k, v in request["constraints"].items()
                for field, value in v.items()
            )
        ):
            raise ValueError("input assistance or user constraints differ")
        # Version 1 recorded the initial unsolved analysis, before GPU repair.
        analyze_plan = analyze if record["analysis"]["unresolved"] and request["version"] == 1 else infer
        for index, attempt in enumerate(record["attempts"]):
            if attempt["input_id"] != fingerprint(attempt["case"]) or attempt["passed"] != (
                index == len(record["attempts"]) - 1
            ):
                raise ValueError("invalid input probe sequence")
        if (
            record != read_checkpoint(bundle / "intake.json", identity)
            or fingerprint(record) != plan["intake_sha256"]
            or record["spec"] != load_object(bundle / "input-spec.json")
            or record["digests"] != digests
            or record["runtime"] != plan["runtime"]
            or record["analysis"] != analyze_plan(source, plan["entry"], record["constraints"], limit=record["limit"])
            or not record["attempts"]
            or len(record["attempts"]) > record["request"]["probes"]
        ):
            raise ValueError("frozen inference or probe record differs")
    if (
        cases != {k: digests[k] for k in ("visible", "selection")}
        or set(digests) != set(ROLES)
        or len({tuple(x) for x in digests.values()}) != 3
        or (plan.get("proposal") and plan["proposal"]["holdouts"] != ["selection"])
    ):
        raise ValueError("role or input fingerprints differ")
    return verified_final(bundle, plan, settings, context, winner, summary["final_validation"])


def verified_final(bundle, plan, settings, context, winner, final):
    digests = plan["input_digests"]
    if not winner:
        if final != {"status": "skipped_no_winner"} or (bundle / "check-final.json").exists():
            raise ValueError("final validation without a selected patch")
        return None
    binding = final_binding(context, winner, digests["final"])
    if (
        final != read_checkpoint(bundle / "check-final.json", binding)
        or final["input_sha256"] != digests["final"]
        or final["candidate_id"] != winner["candidate_id"]
    ):
        raise ValueError("final validation identity differs")
    check = final["check"]
    if "economics" in winner:
        from kernalagent.runtime.inductor import validate_preparation
        from kernalagent.runtime.triton import symbol

        validate_preparation(check, binding, case=validation_case(plan, settings["final"]), legacy=plan["contract"] == 6,
                             kernel=symbol(winner["candidate_id"]))
    elif "execution" in check:
        raise ValueError("unexpected compiled final check")
    if final["status"] == "failed" and check["passed"] is False:
        return None
    if (
        final["status"] != "passed"
        or check["passed"] is not True
        or any(check[k] != settings[k] for k in ("rtol", "atol"))
        or not 0 <= check["max_abs_error"] < math.inf
    ):
        raise ValueError("inconsistent final validation")
    return winner
