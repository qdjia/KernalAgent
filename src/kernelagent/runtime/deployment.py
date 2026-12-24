import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import ModuleType
from kernelagent.benchmarking.costs import CALLS, SAMPLED, assessment, cache_state
from kernelagent.benchmarking.experiment import load_object
from kernelagent.benchmarking.pair import fingerprint
from kernelagent.runtime.inductor import diagnostic, diagnostics
from kernelagent.runtime.triton import Direct, symbol
from kernelagent.runtime.inputs import (OutputMismatch, checked_call, compare_result, inputs_for, load_entry,
                                        validation_case, witness_plan)


def rebuilt_binary_matches(summary, name, check):
    if "binaries" not in summary["deployment"]:
        return True
    frozen = summary["final_validation"]["check"] if name == "final" else summary["correctness"][name]
    return check["execution"]["binary"] == frozen["execution"]["binary"]


def rebuild(archive):
    """Explicit trusted execution only. Offline verification does not load any entry."""
    import torch
    from kernelagent.runtime.inductor import environment, prepare
    from kernelagent.runtime.inputs import verify_materialized
    from kernelagent.evidence.verify import open_source_evidence
    from kernelagent.runtime.trials import sysinfo

    with open_source_evidence(archive) as (folder, proof), torch.no_grad():
        summary = load_object(folder / "summary.json")
        if "deployment" not in summary:
            return dict(failure="no_recommendation")
        spec = summary["deployment"]
        if spec["runtime"] != sysinfo() or spec["environment"] != environment():
            return dict(failure="environment_mismatch")
        kernel = symbol(spec["candidate_id"])
        base, candidate = entries(folder / "original.py", folder / spec["source"], spec["entry"],
                                  kernel, spec["source_sha256"])
        settings = summary["inputs"]
        plan = load_object(folder / "plan.json")["result"]
        if "alternates" not in plan:
            plan["alternates"] = witness_plan(settings, plan["input_digests"])
        results = {}
        for case in [*settings["scenarios"], settings["final"]]:
            name = case["name"]
            digests = plan["input_digests"][name]
            args, actual = inputs_for(case)
            try:
                verify_materialized(case, args, actual, digests)
            except ValueError:
                return dict(failure="input_mismatch", scenario=name)
            config = dict(settings, case=validation_case(plan, case), kernel=kernel)
            check, _ = prepare(base, candidate, args, config, fingerprint([spec, digests]))
            if not check["passed"]:
                return dict(failure="validation", scenario=name, kind=check["kind"],
                            **{k: check[k] for k in ("stage", "error_type", "winerror") if k in check})
            if not rebuilt_binary_matches(summary, name, check):
                return dict(failure="execution", kind="binary_mismatch", scenario=name)
            results[name] = check
        process = launch(folder, spec["entry"], settings, plan=plan, kernel=kernel, digest=spec["source_sha256"],
                         binaries=spec.get("binaries"))
        if "failure" in process:
            return process
        fresh = assessment(process, spec, plan["input_digests"])
        return dict(run_id=proof["run_id"], deployment=spec["candidate_id"], checks=results, fresh_process=fresh)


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
            child = subprocess.run([sys.executable, "-m", "kernelagent.runtime.deployment", action, str(reply)],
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
    from kernelagent.runtime.inductor import unavailable, validate_preparation
    from kernelagent.runtime.trials import verify_check

    if not isinstance(result, dict):
        raise ValueError("invalid worker envelope")
    if "failure" in result:
        if (result["failure"] not in {"child_error", "timeout", "invalid_response", "unavailable", "toolchain",
                                      "semantic", "execution", "input_mismatch", "environment_mismatch",
                                      "validation", "no_recommendation", "insufficient"}
                or result.keys() - {"failure", "exit_code", "scenario", "kind", "detail", "position", "stage",
                                    "graphs", "dispatches", "winerror", "error_type"}):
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
        if request.get("kernel"):
            spec.update(symbol=request["kernel"])
            if request.get("binaries") is not None:
                spec["binaries"] = request["binaries"]
        assessment(result, spec, digests)
    elif action == "rebuild":
        from kernelagent.evidence.verify import open_source_evidence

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
            validate_preparation(check, fingerprint([spec, plan["input_digests"][name]]), case=validation_case(plan, case),
                                 kernel=symbol(spec["candidate_id"]))
            verify_check(case, check, settings)
            if not rebuilt_binary_matches(summary, name, check):
                raise ValueError("rebuilt Triton binary differs")
        fresh = result["fresh_process"]
        if "failure" in fresh["observed"] or fresh != assessment(fresh["observed"], spec, plan["input_digests"]):
            raise ValueError("invalid rebuild deployment")


def launch(folder, entry, settings, *, candidate=None, plan=None, kernel=None, digest=None, binaries=None):
    # The parent alone uses the frozen plan. Never pass Final to the deployment workload.
    return isolated("measure", dict(original=str((folder / "original.py").resolve()),
                    candidate=str((candidate or folder / "candidate.py").resolve()), entry=entry, kernel=kernel, digest=digest, binaries=binaries,
                    settings={k: settings[k] for k in ("scenarios", "rtol", "atol")}), plan=plan)


def entries(original, candidate, entry, kernel, digest):
    code = candidate.read_bytes()
    if digest and hashlib.sha256(code).hexdigest() != digest:
        raise ValueError("deployment source differs from selected trial")
    return (load_entry(original.read_bytes().decode(), original, entry),
            load_entry(code.decode(), candidate, entry, kernel=kernel))


def measure(original, candidate, entry, settings, kernel=None, digest=None, binaries=None):
    import torch
    from kernelagent.runtime.inductor import Compiled, environment
    from kernelagent.runtime.trials import sysinfo

    if not torch.cuda.is_available():
        return dict(failure="unavailable", kind="no_cuda", stage="setup")
    runtime = sysinfo()
    caches = cache_state()
    base, candidate = entries(Path(original), Path(candidate), entry, kernel, digest)
    if not kernel:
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
            compiled = Direct(candidate, kernel) if kernel else Compiled(candidate)
            wrapper = (perf_counter() - start) * 1000
            for case in settings["scenarios"]:
                label, stage, position = case["name"], "inputs", None
                args, digests = inputs_for(case)
                row = rows[label] = dict(inputs=digests)
                if binaries is not None:
                    compiled.expected = binaries[label]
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
                if binaries is not None:
                    if compiled.mismatch:
                        return dict(failure="execution", kind="binary_mismatch", stage=stage, scenario=label)
                    row["binary"] = compiled.last_binary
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
                if binaries is not None:
                    compiled.expected = binaries[label]
                before = compiled.calls
                maximum = 0.0
                for position in range(1, CALLS + 1):
                    output = checked_call(compiled.fn, args)
                    maximum = max(maximum, compare_result(reference, output, settings)["max_abs_error"])
                if binaries is not None and compiled.mismatch:
                    return dict(failure="execution", kind="binary_mismatch", stage=stage, scenario=label)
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
    except (ImportError, OSError, RuntimeError) as exc:
        if kernel and stage != "wrapper" and compiled.mismatch:
            return dict(failure="execution", kind="dispatch", stage=stage, scenario=label)
        detail = diagnostic(exc, stage)
        toolchain = detail["winerror"] or isinstance(exc, (ImportError, OSError))
        return dict(failure="toolchain" if toolchain else "execution", kind=type(exc).__name__, scenario=label, **detail)
    return dict(runtime=runtime, environment=environment(), caches=caches, calls=CALLS, sampled=list(SAMPLED),
                wrapper_ms=wrapper, cache_hits=compiled.cached, graphs=compiled.graphs, rows=rows,
                **({"symbol": kernel} if kernel else {}))


if __name__ == "__main__":
    from kernelagent.benchmarking.experiment import save_result

    action, path = sys.argv[1:]
    request = json.load(sys.stdin)
    if action == "measure":
        result = measure(**request)
    elif action == "probe":
        result = diagnostics()
    elif action == "rebuild":
        result = rebuild(Path(request["archive"]))
    save_result(Path(path), result)
