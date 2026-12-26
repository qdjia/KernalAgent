import os
import platform
import shutil
import sys
from importlib import metadata, util
from pathlib import Path
from time import perf_counter
from types import ModuleType
from kernelagent.analysis.activity import capture_trace, read_trace
from kernelagent.analysis.graph import valid_time
from kernelagent.benchmarking.costs import assessment, cache_state, economics, research_break_even
from kernelagent.benchmarking.pair import fingerprint
from kernelagent.optimization import fusion, reduction
from kernelagent.runtime.inputs import MAX_WITNESSES, witness_indices
from kernelagent.runtime.triton import Direct, launch_block, row_anchor, symbol

POLICY_VERSION = 13
CONFIG = dict(backend="inductor", mode="default", fullgraph=True, dynamic=False)


def policy(request, expected_calls, limit, *, version=4, kernel_search=None, calibrate=False):
    backends = ("auto", "inductor", "triton") if version >= 5 else ("auto", "inductor")
    if request not in backends or type(limit) is not int or not 0 <= limit <= 16:
        raise ValueError("expected auto/inductor/triton and a compile budget of 0..16 plans")
    if expected_calls is not None and (type(expected_calls) is not int or expected_calls < 1):
        raise ValueError("expected calls must be a positive integer per scenario")
    if version >= 7:
        if request not in ("triton", "auto") or kernel_search not in ("single", "fixed", "feedback"):
            raise ValueError("kernel search requires auto or triton and a valid strategy")
        if calibrate and (version < 8 or request != "triton" or calibrate is not True):
            raise ValueError("timing calibration requires --backend triton")
        return dict(version=version, request=request, expected_calls=expected_calls, limit=limit,
                    **({"calibrate": True} if calibrate else {}),
                    config=fusion.SCHEDULED if request == "triton" else CONFIG, kernel_search=kernel_search)
    config = fusion.CURRENT if version >= 6 else fusion.CONFIG
    return dict(version=version, request=request, expected_calls=expected_calls, limit=limit,
                config=config if request == "triton" else CONFIG)


def environment():
    import torch

    triton = util.find_spec("triton")
    packages = {d.name: d.version for d in metadata.distributions()
                if d.name.lower() in ("triton", "triton-windows")}
    tcc = triton and triton.origin and Path(triton.origin).parent / "runtime/tcc/tcc.exe"
    return dict(torch=str(torch.__version__), cuda_build=torch.version.cuda,
                python=platform.python_version(), system=platform.system(), cuda=torch.cuda.is_available(),
                capability=list(torch.cuda.get_device_capability()) if torch.cuda.is_available() else None,
                compile_api=callable(getattr(torch, "compile", None)), backends=sorted(torch._dynamo.list_backends()),
                triton=packages if triton else {}, bundled_tcc=bool(tcc and tcc.exists()),
                cl=bool(shutil.which("cl")), nvcc=bool(shutil.which("nvcc")))


def unavailable(env):
    for ready, reason in ((env["cuda"], "no_cuda"), (env["compile_api"], "no_compile_api"),
                          ("inductor" in env["backends"], "backend_missing"), (env["triton"], "triton_missing")):
        if not ready:
            return reason


class Compiled:
    """Observe invocation of Inductor's returned callable, including during timing."""

    def __init__(self, fn):
        import torch

        self.graphs = self.calls = 0
        self.cached = []
        self.fn = torch.compile(fn, **{**CONFIG, "backend": self.compile_graph})

    def compile_graph(self, gm, inputs):
        import torch
        from torch._dynamo.utils import counters

        self.graphs += 1
        stats = counters["inductor"]
        hits = stats["fxgraph_cache_hit"]
        execute = torch._dynamo.lookup_backend("inductor")(gm, inputs)
        self.cached.append(stats["fxgraph_cache_hit"] > hits)

        def counted(*args):
            self.calls += 1
            return execute(*args)

        return counted


def calls_per_arm(settings):
    return settings["warmup"] + settings["samples"] * settings["block_size"]


def validation_calls(check):
    # First execution, repeat, retained output, alternate inputs, traced execution.
    return 4 + len(check["witnesses"]) + int("empty_trace_ms" in check.get("execution", {}))


def diagnostic(exc, stage):
    # Compiler wrappers may retain the OS error only as their cause.
    cause = exc.__cause__ or exc.__context__
    code = getattr(exc, "winerror", None) or getattr(cause, "winerror", None)
    return dict(stage=stage, error_type=type(exc).__name__, winerror=code)


def failure_outcome(kind):
    if kind in ("dll_load", "toolchain", "no_cuda", "triton_missing", "no_compile_api", "backend_missing", "oom"):
        return "environment_unavailable"
    if kind in ("compile", "wrapper", "graph_break", "timeout"):
        return "compile_failed"
    if kind in ("binary_mismatch", "dispatch_mismatch", "recompiled", "insufficient"):
        return kind
    return {"unconfirmed": "execution_unconfirmed", "execution": "execution_failed"}.get(kind, "correctness_failed")


def prepare(base, candidate, args, settings, identity):
    import torch
    from torch._dynamo.exc import FailOnRecompileLimitHit, Unsupported
    from kernelagent.runtime.trials import check_candidate

    torch.cuda.synchronize()
    start = perf_counter()
    memory = torch.cuda.memory_allocated()
    record = dict(identity=identity, actual=None, graphs=0, calls=0, cache_hits=[], kernels=None)
    compiled = None
    phase = "wrapper"
    # Dynamo resolves imported globals through the module of an exec-loaded entry.
    module = candidate.__module__
    transient = module == "kernelagent_user_source" and module not in sys.modules
    if transient:
        namespace = ModuleType(module)
        namespace.__dict__.update(candidate.__globals__)
        sys.modules[module] = namespace
    try:
        kernel = settings.get("kernel")
        compiled = Direct(candidate, kernel) if kernel else Compiled(candidate)
        if kernel:
            phase = "compile"
            record.update(compiled.warmup(args))
            if launch_block(kernel) is not None:
                record["block"] = compiled.block
        record["wrapper_ms"] = (perf_counter() - start) * 1000
        phase = "compile"

        def first(*values):
            nonlocal phase
            then = perf_counter()
            out = compiled.fn(*values)
            torch.cuda.synchronize()
            record["first_ms"] = (perf_counter() - then) * 1000
            phase = "execution"
            return out

        check = check_candidate(base, compiled.fn, args, settings, first=first)
        if check["passed"]:
            phase = "confirmation"
            torch.cuda.synchronize()
            expected = validation_calls(check)
            for attempt in range(2):
                started = perf_counter()
                with capture_trace() as (trace, failure):
                    compiled.fn(*args)
                    torch.cuda.synchronize()
                events = read_trace(trace, set())["activities"]
                names = [e["name"] for e in events if e["kind"] == "kernel"]
                record["kernels"] = None if failure else len(names)
                if kernel:
                    record["activity"] = names
                # Only an empty observation with an intact dispatch may be rechecked.
                if (attempt or failure or names or compiled.graphs != 1 or compiled.calls != expected
                        or kernel and compiled.hashes != {record["binary"]}):
                    break
                record["empty_trace_ms"] = (perf_counter() - started) * 1000
                expected += 1
            if kernel and compiled.hashes and compiled.hashes != {record["binary"]}:
                check = dict(passed=False, kind="binary_mismatch", reason="Triton binary differs from warmup")
            elif compiled.graphs != 1 or compiled.calls != expected or not record["kernels"]:
                kind = "recompiled" if compiled.graphs > 1 else "unconfirmed"
                check = dict(passed=False, kind=kind, reason="expected one full graph and all planned dispatches with GPU work")
            elif kernel and record["activity"] != [kernel]:
                check = dict(passed=False, kind="dispatch_mismatch", reason="unexpected Triton GPU activity")
            else:
                record["actual"] = "triton" if kernel else "inductor"
    except (torch.cuda.OutOfMemoryError, torch.cuda.CudaError, torch.cuda.AcceleratorError):
        raise
    except (RuntimeError, ImportError, OSError, AssertionError, TypeError, ValueError, FailOnRecompileLimitHit) as exc:
        detail = diagnostic(exc, phase)
        if kernel and compiled and compiled.mismatch:
            kind = "dispatch_mismatch"
        elif isinstance(exc, FailOnRecompileLimitHit):
            kind = "recompiled"
        elif isinstance(exc, Unsupported):
            kind = "graph_break"
        elif detail["winerror"] in (126, 127, 193, 623, 1114):
            kind = "dll_load"
        elif isinstance(exc, TimeoutError):
            kind = "timeout"
        elif isinstance(exc, (OSError, ImportError)) or isinstance(exc.__cause__, (OSError, ImportError)):
            kind = "toolchain"
        elif "CUDA error:" in str(exc) or "CUDA out of memory" in str(exc):
            raise
        else:
            kind = "unconfirmed" if phase == "confirmation" else phase
        check = dict(passed=False, kind=kind, reason=f"{type(exc).__name__}: {kind}", **detail)
    finally:
        if transient:
            del sys.modules[module]
    if compiled:
        record.update(graphs=compiled.graphs, calls=compiled.calls, cache_hits=compiled.cached)
    record.update(elapsed_ms=(perf_counter() - start) * 1000, allocated_delta=torch.cuda.memory_allocated() - memory)
    check["execution"] = record
    return check, compiled


def diagnostics():
    import torch
    from kernelagent.benchmarking.timing import driver_version

    try:
        initial = cache_state()
        env = environment()
        check = probe(env)
    except (OSError, ImportError, RuntimeError) as exc:
        detail = diagnostic(exc, "probe")
        kind = "dll_load" if detail["winerror"] else "toolchain" if isinstance(exc, (OSError, ImportError)) else "cuda_runtime"
        return dict(check=dict(passed=False, kind=kind, reason=type(exc).__name__, **detail))
    paths = {}
    for key in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"):
        if key in os.environ:
            path = Path(os.environ[key])
            paths[key] = dict(exists=path.is_dir(), writable=os.access(path, os.W_OK))
    return dict(environment=env, device=torch.cuda.get_device_name() if env["cuda"] else None,
                driver=driver_version(), initial_cache=initial, caches=paths, check=check)


def probe(env):
    reason = unavailable(env)
    if reason:
        return {"passed": False, "kind": reason, "reason": reason}

    import torch

    def op(x, y):
        return torch.sigmoid(x) * y + x

    with torch.no_grad():
        x = torch.linspace(-1, 1, 8192, device="cuda")
        result, _ = prepare(op, op, (x, x.flip(0)), dict(rtol=1e-5, atol=1e-6), "probe")
        return {**result, "free_bytes": torch.cuda.mem_get_info()[0]}


def validate_preparation(check, identity, *, case=None, legacy=False, kernel=None):
    record = check["execution"]
    if "empty_trace_ms" in record and (not valid_time(record["empty_trace_ms"])
                                      or record["empty_trace_ms"] + record["first_ms"] + record["wrapper_ms"] > record["elapsed_ms"]):
        raise ValueError("invalid execution recheck cost")
    if (record["identity"] != identity or not valid_time(record["elapsed_ms"])
            or any(not valid_time(record[k]) for k in ("first_ms", "wrapper_ms") if k in record)
            or type(check["passed"]) is not bool
            or any(type(record[k]) is not int or record[k] < 0 for k in ("calls", "graphs"))
            or any(type(hit) is not bool for hit in record["cache_hits"])):
        raise ValueError("backend preparation identity or counters differ")
    block = launch_block(kernel) if kernel else None
    if kernel and (anchor := row_anchor(kernel)) is not None and (check["passed"] or "binary" in record):
        schedule = reduction.schedule(case["args"][anchor]["shape"])
        if any(type(record.get(k)) is not int or record[k] != v for k, v in schedule.items()):
            raise ValueError("Triton row schedule differs from input")
        block = schedule["block"]
    if check["passed"]:
        if not legacy:
            rows = check.get("witnesses", [])
            indices = [w["index"] for w in rows]
            if case:
                required = witness_indices(case)
                if "witnesses" in case:
                    if indices != required or indices != [w["index"] for w in case["witnesses"]]:
                        raise ValueError("incomplete alternate-input coverage")
                elif indices != required[:MAX_WITNESSES]:
                    raise ValueError("alternate arguments differ")
            if (not rows or any(type(w["index"]) is not int or w["changed"] is not True
                                or not valid_time(w["error"]) for w in rows)
                    or check["cross_call_error"] != max(w["error"] for w in rows)):
                raise ValueError("missing or inconsistent alternate-input evidence")
        if kernel and (record["activity"] != [kernel] or record["kernels"] != 1
                       or record.get("block") != block
                       or record["cache"] not in ("disk", "memory", "compiled")
                       or not valid_time(record["jit_ms"]) or record["jit_ms"] > record["wrapper_ms"]
                       or len(bytes.fromhex(record["binary"])) != 32):
            raise ValueError("unconfirmed Triton compilation or launch")
        expected = 5 if legacy else validation_calls(check)
        if (check.get("kind") or "reason" in check or "failure" in check
                or not valid_time(check["cross_call_error"]) or record["actual"] != ("triton" if kernel else "inductor")
                or record["calls"] != expected or record["graphs"] != 1
                or len(record["cache_hits"]) != (0 if kernel else 1) or type(record["kernels"]) is not int or record["kernels"] <= 0
                or not {"wrapper_ms", "first_ms"} <= record.keys()
                or record["wrapper_ms"] + record["first_ms"] > record["elapsed_ms"]):
            raise ValueError("unconfirmed compiled execution")
    elif record["actual"] is not None or not check.get("reason") or not check.get("kind"):
        raise ValueError("inconsistent failed compilation")


def visible_kernels(catalog):
    return max((scene["coverage"]["kernel"]["count"] / scene["repeats"]
                for scene in catalog["analysis"].values() if scene["complete"]), default=0)


def exclusion(plan, catalog, visible):
    limits = plan["limits"]
    if not plan["compiler"]["limit"] or limits["pair_budget"] < limits["pairs_per_candidate"]:
        return "budget"
    if plan["contract"] >= 7:
        if plan["compiler"]["request"] == "auto":
            if plan["compiler"]["expected_calls"] == 1:
                return "single_invocation"
            if visible_kernels(catalog) < 2:
                return "no_visible_chain"
        if not any(r["cuda_us"] for p in visible for r in p["rows"]):
            return "no_visible_gpu_activity"
    return None


def direct_unavailable(env):
    if not env["cuda"]:
        return "no_cuda"
    if not env["triton"]:
        return "triton_missing"


def direct_capability(env):
    # Availability alone never proves JIT or dispatch.
    reason = direct_unavailable(env)
    return dict(passed=False, kind=reason, reason=reason) if reason else dict(passed=True, stage="available")


def probe_plan(plan):
    env, config = plan["environment"], plan["compiler"]
    if config["request"] == "triton":
        return direct_capability(env)
    if config["request"] == "auto" and config["version"] >= 6:
        return dict(inductor=probe(env), triton=direct_capability(env))
    return probe(env)


def check_policy(plan, catalog, visible):
    config = plan["compiler"]
    expected = policy(config["request"], config["expected_calls"], config["limit"],
                      version=plan["contract"] - 5, kernel_search=config.get("kernel_search"),
                      calibrate=config.get("calibrate", False))
    if plan["contract"] >= 13 and (type(plan["sm_count"]) is not int or plan["sm_count"] <= 0):
        raise ValueError("invalid multiprocessor count")
    if fingerprint(config) != fingerprint(expected):
        raise ValueError("unknown execution policy")
    capability = plan["probe"]
    reason = exclusion(plan, catalog, visible)
    if plan["contract"] >= 7 and bool(plan["environment"]) != (reason is None):
        raise ValueError("unexpected compiler environment for probe decision")
    if not reason and config["request"] == "triton":
        if capability != direct_capability(plan["environment"]):
            raise ValueError("invalid Triton capability record")
        return
    if not reason and config["version"] >= 6 and config["request"] == "auto":
        if set(capability) != {"triton", "inductor"} or capability["triton"] != direct_capability(plan["environment"]):
            raise ValueError("invalid independent capability records")
        capability = capability["inductor"]
    reason = reason or unavailable(plan["environment"])
    if reason:
        if capability != dict(passed=False, kind=reason, reason=reason):
            raise ValueError("invalid backend availability")
    else:
        validate_preparation(capability, "probe", case=dict(args=[{}, {}]), legacy=plan["contract"] == 6)


def expand(catalog, plan, visible, source=None):
    """Extend the AST-deduplicated catalog with distinct execution identities."""
    config = plan["compiler"]
    direct = config["request"] == "triton"
    forced = config["request"] != "auto"
    eager = catalog["eligible"]
    compiled = []
    hot = [row for profile in visible for row in profile["rows"] if row["cuda_us"]]
    kernels = visible_kernels(catalog)
    capability = plan["probe"]
    reason = capability.get("inductor", capability).get("kind")
    if config["version"] == 1 and not reason and not hot:
        reason = "no visible GPU evidence"
    if config["version"] == 1 and not reason and not forced and (kernels < 2 or config["expected_calls"] == 1):
        reason = "single invocation or no observed multi-kernel chain"
    independent = config["version"] >= 6
    fusion_reason = capability.get("triton", capability).get("kind") if independent else reason
    if not reason or not fusion_reason:
        original = dict(id="original", source_sha256=plan["source_sha256"], origin="original",
                        lines=[min(r["line"] or 1 for r in hot), max(r["line"] or 1 for r in hot)],
                        opportunities=[r["id"] for scene in catalog["analysis"].values() for r in scene["opportunities"]][:3],
                        top_hotspots=[{k:r[k] for k in ("id","line","operator","cuda_us")} for r in hot[:3]],
                        evidence=[r["id"] for r in hot], cuda_us_by_case={
                            p["name"]: sum(r["cuda_us"] or 0 for r in p["rows"]) for p in visible})
        if config["version"] >= 5 and not fusion_reason and (direct or not forced):
            if kernels < 2 or not all(scene["complete"] for scene in catalog["analysis"].values()):
                fusion_reason = "requires a complete multi-kernel graph"
            else:
                try:
                    compiled.append(fusion.fusion_candidate(source, plan, visible, original))
                except ValueError as exc:
                    fusion_reason = str(exc)
        for item in ([] if direct or reason else [original, *eager]):
            if item["origin"] == "model_generation":
                continue
            compiled.append(dict(item, id="inductor-" + item["id"], implementation=item["id"],
                                 strategy="compile_fullgraph", direct_inputs=False,
                                 hypothesis="Test whole-entry fusion and intermediate storage reduction",
                                 risk="Preserve layout, aliases, precision and repeated-call semantics"))
    inductor_reason = reason
    if compiled:
        reason = None
    catalog["eligible"] = compiled if forced else compiled[:1] + eager + compiled[1:]
    catalog["compiler"] = dict(limit=config["limit"], visible_kernels=kernels, excluded=reason)
    if independent:
        backends = {"inductor": inductor_reason, "triton": fusion_reason}
        catalog["compiler"]["backends"] = {name: reason for name, reason in backends.items()
                                          if not forced or name == config["request"]}
    if config["version"] >= 5:
        catalog["compiler"].update(fusion_excluded=fusion_reason, generation_ms=0)
    catalog["selected"] = next((r["id"] for r in catalog["eligible"]), None)
    catalog["reason"] = reason or "full-graph Inductor plans ranked by visible kernel evidence"
    if direct or compiled and compiled[0]["implementation"] == "triton":
        catalog["reason"] = reason or fusion_reason or "fuse the complete visible pointwise chain before library compilation"
        if compiled and compiled[0]["strategy"] == "row_fusion":
            stages = compiled[0]["program"].get("reductions", ())
            catalog["reason"] = ("fuse two dependent last-axis reductions per row" if len(stages) == 2
                                 else "fuse one last-axis reduction per row")
    if compiled and plan.get("proposal"):
        catalog["mixed"] = True
    return catalog


def evaluate(checks, measurements, plan, score, restart_failure=None):
    if restart_failure:
        return dict(score=None, outcome="restart_failed", economics={}, restart_failure=restart_failure)
    value, outcome = score(checks, measurements)
    if outcome == "correctness_failed" and plan.get("contract", 0) >= 15:
        outcome = failure_outcome(next(c["kind"] for c in checks.values() if not c["passed"]))
    if not any("execution" in c for c in checks.values()):
        if value is not None and plan.get("compiler", {}).get("expected_calls"):
            value = min(m["baseline_ms"] / m["candidate_ms"] for m in measurements.values())
        return dict(score=value, outcome=outcome)
    for name, row in measurements.items():
        info = checks[name]["execution"]
        for pair in row["pairs"]:
            arms = pair["order"].count("candidate")
            if not arms:
                continue
            execution = pair["execution"]
            if (execution["graphs"] != 1 or execution["dispatches"] != arms * pair["binding"]["calls_per_arm"]
                    or info.get("actual") == "triton" and execution["binaries"] != [info["binary"]]):
                return dict(score=None, outcome="measurement_path_changed", economics={})
    calls = plan["compiler"]["expected_calls"]
    costs = economics(checks, measurements, calls, legacy=plan.get("contract") == 6) if value is not None else {}
    if None in costs.values() or any(c.get("kind") == "insufficient" for c in checks.values()):
        return dict(score=None, outcome="insufficient", economics={})
    if costs and any(c["break_even_calls"] is None or calls and c["candidate_total_ms"] >= c["baseline_total_ms"]
                     for c in costs.values()):
        value, outcome = None, "not_amortized"
    elif costs and calls:
        value = min(c["baseline_total_ms"] / c["candidate_total_ms"] for c in costs.values())
    return dict(score=value, outcome=outcome, economics=costs)


def expected_binaries(plan, winner):
    if plan["contract"] >= 11 and symbol(winner["candidate_id"]):
        return {name: check["execution"]["binary"] for name, check in winner["correctness"].items()}


def deployment_decision(plan, winner, process):
    """Only a post-Final compiled winner needs a deployment disposition."""
    if not winner or "economics" not in winner:
        return winner, {}

    result = dict(candidate_id=winner["candidate_id"], source_sha256=winner["candidate_sha256"],
                entry=plan["entry"], config=CONFIG, runtime=plan["runtime"], environment=plan["environment"],
                expected_calls=plan["compiler"]["expected_calls"], source="candidate.py", inputs="input-spec.json",
                invocation="torch.compile(entry, **config) under torch.no_grad()", scenarios=list(winner["correctness"]),
                inputs_sha256=plan["inputs_sha256"], economics=winner["economics"])
    if symbol(winner["candidate_id"]):
        result.update(config=fusion.CURRENT if plan["contract"] >= 11 else fusion.CONFIG,
                      symbol=symbol(winner["candidate_id"]), invocation="entry(*inputs) under torch.no_grad()")
        if binaries := expected_binaries(plan, winner):
            result["binaries"] = binaries
        if plan["contract"] >= 12:
            if row_anchor(result["symbol"]) is not None:
                result["config"] = reduction.config_for(plan["compiler"]["version"])
            else:
                result["config"] = dict(fusion.SCHEDULED, block=launch_block(result["symbol"]))
    if plan["contract"] >= 7:
        fresh = assessment(process, result, plan["input_digests"], contract=plan["contract"])
        if fresh["scope"] == "rejected":
            return None, {"deployment_failure": process}
        result["fresh_process"] = fresh
    return winner, {"deployment": result}


def restart_records(folder, case, identity, *, legacy=False, kernel=None):
    from kernelagent.runtime.trials import read_checkpoint

    prefix = f"restart-{case['name']}-"
    paths = set(folder.glob(prefix + "*.json"))
    for index in range(len(paths)):
        path = folder / f"{prefix}{index}.json"
        if path not in paths:
            raise ValueError("non-contiguous runtime rebuilds")
        check = read_checkpoint(path, fingerprint([identity, index]))
        validate_preparation(check, identity, case=case, legacy=legacy, kernel=kernel)
        yield path, check


def restart_failure(records, binary=None):
    # Only an explicit transient environment failure may be retried.
    for path, check in records:
        if binary and check["passed"] and check["execution"]["binary"] != binary:
            return dict(evidence=path.name, kind="binary_mismatch")
        if not check["passed"] and check["kind"] not in {"toolchain", "dll_load", "timeout", "oom"}:
            return dict(evidence=path.name, kind=check["kind"])


def record_restart(folder, case, check, identity, *, kernel=None):
    from kernelagent.runtime.trials import cached

    validate_preparation(check, identity, case=case, kernel=kernel)
    prefix = f"restart-{case['name']}-"
    index = len(list(folder.glob(prefix + "*.json")))
    path = folder / f"{prefix}{index}.json"
    cached(path, fingerprint([identity, index]), lambda: check)
    return path, check


def accounting(plan, summary, restarts):
    from kernelagent.runtime.trials import trial_pairs

    attempts = [t for t in summary["attempts"] if "economics" in t]
    checks = [c for t in attempts for c in t["correctness"].values()]
    final = summary["final_validation"].get("check", {})
    if "execution" in final:
        checks.append(final)
    checks.extend(restarts)
    records = [c["execution"] for c in checks]
    pairs = [pair for trial in attempts for pair in trial_pairs(trial)]
    result = dict(policy=plan["compiler"], probe=plan["probe"], plans=len(attempts), prepares=len(checks),
                confirmed=sum(c["passed"] for c in checks), restarts=len(restarts),
                fx_cache_hits=sum(sum(r["cache_hits"]) for r in records),
                prepare_ms=sum(r["elapsed_ms"] for r in records), pairs=len(pairs),
                warmup_ms=sum(p["execution"]["warmup_ms"] for p in pairs if "execution" in p),
                recompiled=sum(r["graphs"] > 1 for r in records),
                path_changed=sum(t["outcome"] == "measurement_path_changed" for t in attempts))
    if plan["contract"] >= 12:
        result.update(generation_ms=summary["selection"]["compiler"]["generation_ms"]
                      + sum(c.get("generation_ms", 0) for c in summary["choices"]),
                      direct_pairs=sum(len(t.get("direct", {}).get("pairs", [])) for t in attempts),
                      research_break_even=research_break_even(summary))
    return result
