import difflib
import hashlib
import json
import math
from statistics import median
from time import perf_counter
from kernelagent.analysis.graph import valid_time
from kernelagent.benchmarking.experiment import load_object, save_result, save_text
from kernelagent.benchmarking.pair import fingerprint
from kernelagent.benchmarking.quality import measurement_quality, qualify, verify_intervals
from kernelagent.benchmarking.rounds import NOISE_MULTIPLIER, evaluate
from kernelagent.evidence.portfolio import sha256
from kernelagent.optimization.rules import validate_source_filename
from kernelagent.runtime.inputs import (InvalidInput, OutputMismatch, check_reference, checked_call,
                                        compare_outputs, compare_result, input_failure,
                                        load_entry, measure_entry, profile_entry, validate_inputs)


FASTER = "候选更快"


def cached(path, identity, produce):
    """Commit one unit atomically and reuse it only for the same sealed conditions."""
    if path.is_file():
        return read_checkpoint(path, identity), True
    result = produce()
    save_result(path, {"identity": identity, "sha256": fingerprint(result), "result": result})
    return result, False


def read_checkpoint(path, identity=None):
    record = load_object(path)
    digest = fingerprint(record.get("result"))
    if record.get("identity") != (digest if identity is None else identity) or record.get("sha256") != digest:
        raise ValueError(f"stored stage differs from its sealed fingerprint: {path.name}")
    return record["result"]


def sysinfo():
    import torch

    from kernelagent.benchmarking.timing import driver_version

    torch.set_float32_matmul_precision("highest")
    return {"device": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "driver": driver_version(), "matmul_precision": torch.get_float32_matmul_precision()}


def aa_threshold(pairs):
    return NOISE_MULTIPLIER * max(abs(item["medians_ms"][0] - item["medians_ms"][1]) for item in pairs if item["phase"] == "aa")


def paired_statistics(pairs, *, quality=False):
    ab = [item for item in pairs if item["phase"] == "ab"]
    by_role = [dict(zip(item["order"], item["medians_ms"])) for item in ab]
    differences = [item["baseline"] - item["candidate"] for item in by_role]
    threshold = aa_threshold(pairs)
    stats = {"baseline_ms": median(item["baseline"] for item in by_role),
            "candidate_ms": median(item["candidate"] for item in by_role),
            "speedup": median(item["baseline"] / item["candidate"] for item in by_role),
            "deltas_ms": differences, "threshold_ms": threshold, "verdict": evaluate(differences, threshold)}
    return qualify(stats, pairs) if quality else stats


def pair_schedule(name, rounds, *, aa_roles=("baseline", "candidate"), compare=True):
    for phase, roles in (("aa", aa_roles), ("ab", ("compare",) if compare else ())):
        for label in roles:
            for number in range(1, rounds + 1):
                order = [label, label] if phase == "aa" else (["baseline", "candidate"] if number % 2 else ["candidate", "baseline"])
                yield f"{name}-{phase}-{label}-{number}", phase, order


def trial_pairs(trial):
    return ([pair for result in trial["measurements"].values() for pair in result["pairs"]]
            + trial.get("discarded_pairs", []) + trial.get("direct", {}).get("pairs", []))


def arm_record(binding, index, name, artifact, graphs, dispatches, samples):
    identity = dict(backend=name, artifact=artifact, graphs=graphs, dispatches=dispatches)
    return dict(identity, receipt=fingerprint([binding, index, identity, samples]))


def measure_pairs(directory, name, functions, inputs, settings, context, progress, *, measure=measure_entry, binding=None,
                  compare=True, quality=False, compiled=None, replay=False):
    rounds, reused = [], 0
    roles = ("baseline", "candidate") if compare else tuple(functions)
    for filename, phase, order in pair_schedule(name, settings["rounds"], aa_roles=roles, compare=compare):
        pair_id = f"{binding['candidate_id']}/{filename}" if binding is not None else filename

        def benchmark():
            obj = compiled if "candidate" in order else None
            started = perf_counter()
            execution = {}
            arms = []
            host = []

            def sample(fn, **kwargs):
                if binding and "interval" in binding:
                    clocks = []
                    host.append(clocks)
                    divisor = 1000 * settings["block_size"]
                    kwargs["observe"] = lambda _, sent, wall: clocks.append([sent/divisor, wall/divisor])
                return measure(fn, inputs, settings, **kwargs)

            if binding and "arms" in binding:
                samples = []
                for role in order:
                    arm = functions[role]
                    before = arm.calls
                    values = measure(arm.fn, inputs, settings)
                    samples.append(values)
                    arms.append(arm_record([binding, pair_id], len(arms), arm.kernel.__name__,
                                           arm.last_binary, arm.graphs, arm.calls-before, values))
            elif obj is not None:
                before = obj.calls
                costs = {"warmup_ms": 0.0}
                samples = [sample(functions[role] if role == "baseline" else obj.fn, costs=costs)
                           for role in order]
                execution = dict(dispatches=obj.calls-before, graphs=obj.graphs, **costs)
                if hasattr(obj, "hashes"):
                    execution["binaries"] = sorted(obj.hashes)
            else:
                samples = [sample(functions[role]) for role in order]
            result = {"id": pair_id, "phase": phase, "order": order, "samples_ms": samples,
                      "medians_ms": [median(row) for row in samples]}
            if execution:
                result["execution"] = execution
            if host:
                result["host_ms"] = host
            if arms:
                result["arms"] = arms
            if binding is not None:
                result.update(binding=binding, gpu_wall_ms=(perf_counter() - started) * 1000)
            return result

        path = directory / "pairs" / f"{filename}.json"
        identity = fingerprint([context, pair_id, order])
        record, cached_pair = (read_checkpoint(path, identity), True) if replay else cached(path, identity, benchmark)
        if binding is not None and "samples" in settings and (cached_pair or "arms" in binding):
            verify_pair_record(record, pair_id, phase, order, binding, settings["samples"])
        rounds.append({**record, "evidence": path.relative_to(directory).as_posix()})
        reused += int(cached_pair)
        progress(pair_id, cached_pair)
    stats = paired_statistics(rounds, quality=quality) if compare else {"threshold_ms": aa_threshold(rounds)}
    return {**stats, "pairs": rounds, "reused_pairs": reused}


def pilot_protocol(settings):
    return dict(blocks=list(dict.fromkeys((settings["block_size"], 64))), rounds=2, samples=min(9, settings["samples"]))


def calibrate_timing(directory, settings, context, baseline=None, inputs=None, *, measure=measure_entry):
    """Try the requested interval first. Never inspect a candidate or another scene."""
    trials = []
    files = set()
    selected = None
    protocol = pilot_protocol(settings)
    for block in protocol.pop("blocks"):
        pilot = dict(protocol, warmup=settings["warmup"], block_size=block)
        binding = dict(candidate_id="pilot", scenario="visible", plan=context, timing=pilot)
        row = measure_pairs(directory, f"pilot-{block}", {"baseline": baseline}, inputs, pilot,
                            fingerprint(binding), lambda *_: None, measure=measure, binding=binding,
                            compare=False, replay=baseline is None)
        pairs = row["pairs"]
        files.update(p["evidence"] for p in pairs)
        quality = measurement_quality(pairs)
        center = median(ms for p in pairs for ms in p["medians_ms"])
        trials.append(dict(block_size=block, quality=quality, threshold_ms=row["threshold_ms"], center_ms=center,
                           pairs_sha256=fingerprint(pairs), wall_ms=sum(p["gpu_wall_ms"] for p in pairs)))
        if quality["status"] == "stable" and row["threshold_ms"] < center:
            selected = block
            break
    if files != {"pairs/" + p.name for p in (directory / "pairs").glob("pilot-*.json")}:
        raise ValueError("unexpected timing calibration pairs")
    return dict(status="ready" if selected else "failed", selected=selected, trials=trials,
                pairs=len(files), wall_ms=sum(t["wall_ms"] for t in trials))


def all_faster(timings):
    return bool(timings) and all(row["verdict"] == FASTER for row in timings.values())


def freeze_text(path, text):
    if not path.exists():
        save_text(path, text)
    elif path.read_bytes() != text.encode():
        raise ValueError(f"frozen source artifact changed: {path.name}")


def profile_baseline(directory, job, source, inputs_text, context, cases, settings, *, references=None, seed=None):
    path = directory / "original.py"
    freeze_text(path, source)
    freeze_text(directory / "input-spec.json", inputs_text)
    baseline = load_entry(source, path, job["entry"])
    holdouts = job.get("proposal", job).get("holdouts", [])
    profiles, _ = cached(directory / "profile.json", context, lambda: seed if seed is not None else source_profiles(
        baseline, path, source, cases, references, settings, job.get("graph_version"), holdouts))
    if any(case["name"] != profile["name"] or digests != profile["input_sha256"]
           for (case, _, digests), profile in zip(cases, profiles, strict=True)):
        raise ValueError("replay input hashes changed")
    return baseline, profiles


def source_profiles(baseline, path, source, cases, references, settings, graph_version, holdouts):
    profiles = []
    lines = source.splitlines()
    for case, inputs, digests in cases:
        name = case["name"]
        try:
            actual = checked_call(baseline, inputs)
        except (RuntimeError, ValueError, IndexError, TypeError, ArithmeticError) as error:
            kind = input_failure(error)
            if kind in ("execution", "oom"):
                raise
            raise InvalidInput(f"{name}: frozen input failed baseline {kind}: {error}") from error
        capture_check = None
        if references and name in references:
            try:
                capture_check = check_reference(actual, references[name], settings)
            except (AssertionError, ValueError) as error:
                raise InvalidInput(f"{name}: baseline replay differs from captured output: {error}") from error
        visible = name == "visible" if "final" in settings else name not in holdouts
        profile = profile_entry(baseline, path, inputs, graph=bool(graph_version and visible), graph_version=graph_version)
        for index, row in enumerate(profile["rows"], 1):
            row["id"] = f"{case['name']}/op-{index}"
            row["expression"] = lines[row["line"] - 1].strip() if row["line"] else None
        if capture_check is not None:
            profile["capture_check"] = capture_check
        profiles.append({"name": name, "input_sha256": digests, **profile})
    return profiles


def check_candidate(baseline, candidate, inputs, settings, *, first=None):
    expected = checked_call(baseline, inputs)
    compare_outputs(expected, checked_call(baseline, inputs), 0, 0)
    try:
        actual = checked_call(first or candidate, inputs)
        compare_outputs(actual, checked_call(candidate, inputs), 0, 0)
        result = compare_result(expected, actual, settings)
        if first:
            from kernelagent.runtime.inputs import alternatives, snapshot_output, tensor_case, witness_indices

            snapshot, held = checked_call(candidate, inputs, retain=True)
            compare_outputs(actual, snapshot, 0, 0)
            witnesses = []
            case = settings.get("case") or tensor_case(inputs)
            for index, alternate in alternatives(inputs, case):
                try:
                    reference = checked_call(baseline, alternate)
                except (IndexError, ValueError, ZeroDivisionError, RuntimeError) as exc:
                    if input_failure(exc) in ("oom", "execution"):
                        raise
                    return dict(passed=False, kind="insufficient", reason=f"invalid alternate for argument {index}: {exc}")
                try:
                    compare_outputs(expected, reference, settings["rtol"], settings["atol"])
                except OutputMismatch:
                    changed = True
                else:
                    changed = False
                cross = compare_result(reference, checked_call(candidate, alternate), settings)
                compare_outputs(snapshot, snapshot_output(held, inputs), 0, 0)
                witnesses.append(dict(index=index, changed=changed, error=cross["max_abs_error"]))
            tested = [w["index"] for w in witnesses if w["changed"]]
            required = witness_indices(case)
            if not tested or tested != required:
                missing = sorted(set(required) - set(tested))
                return dict(passed=False, kind="insufficient", witnesses=witnesses,
                            reason=f"alternate evidence {len(tested)}/{len(required)}; uncovered arguments {missing}")
            result.update(witnesses=witnesses, cross_call_error=max(w["error"] for w in witnesses))
        return result
    except OutputMismatch as error:
        return {"passed": False, "kind": error.kind, "reason": f"ValueError: {error}"[:400]}
    except (AssertionError, RuntimeError, TypeError, ValueError, AttributeError, NameError, IndexError, ZeroDivisionError) as error:
        if first:
            raise
        return {"passed": False, "kind": "execution", "reason": f"{type(error).__name__}: {error}"[:400]}


def read_source_job(job, source_path, inputs_path):
    source_bytes = source_path.read_bytes()
    inputs_bytes = inputs_path.read_bytes()
    if (hashlib.sha256(source_bytes).hexdigest() != job["source_sha256"] or
            hashlib.sha256(inputs_bytes).hexdigest() != job["inputs_sha256"]):
        raise ValueError("source or input specification fingerprint changed")
    source = source_bytes.decode("utf-8" if job.get("search_version") == 2 else "utf-8-sig")
    inputs_text = inputs_bytes.decode("utf-8")
    raw = json.loads(inputs_text.removeprefix("\ufeff"))
    return source, inputs_text, raw, validate_inputs(raw, source, job["entry"])


def save_candidate(folder, job, source, code, *, kernel=None):
    path = folder / "candidate.py"
    freeze_text(path, code)
    freeze_text(folder / "patch.diff", git_diff_without_final_newline(source, code, job["filename"]))
    return load_entry(code, path, job["entry"], kernel=kernel), sha256(path)


def legacy_context(record, runtime):
    return fingerprint({"source": record["source_sha256"], "inputs": record["inputs_sha256"], "runtime": runtime,
                        "entry": record["entry"], "contract": 1})


def git_diff_without_final_newline(source, candidate, filename):
    lines = difflib.unified_diff(source.splitlines(keepends=True), candidate.splitlines(keepends=True),
                                 fromfile=f"a/{filename}", tofile=f"b/{filename}")
    return "".join(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n" for line in lines)


def verify_candidate_files(folder, source, code, filename):
    candidate = (folder / "candidate.py").read_bytes()
    if candidate != code.encode():
        raise ValueError(f"candidate differs from the reconstructed rewrite: {folder.name}")
    patch = (folder / "patch.diff").read_bytes()
    # Legacy rule archives recorded the basename only in the unified diff.
    if filename is None:
        filename = patch.partition(b"\n")[0].removeprefix(b"--- a/").decode()
    validate_source_filename(filename)
    if patch != git_diff_without_final_newline(source, code, filename).encode():
        raise ValueError(f"diff differs from the reconstructed rewrite: {folder.name}")
    return hashlib.sha256(candidate).hexdigest()


def verify_pair_samples(pair, samples, name):
    rows = pair["samples_ms"]
    if len(rows) != 2 or any(len(row) != samples or
            not all(type(value) in (float, int) and math.isfinite(value) and value > 0 for value in row) for row in rows):
        raise ValueError(f"invalid CUDA samples: {name}")
    if pair["medians_ms"] != [median(row) for row in rows]:
        raise ValueError(f"CUDA sample medians differ: {name}")


def verify_pair_record(pair, pair_id, phase, order, binding, samples):
    if ((pair["id"], pair["phase"], pair["order"], pair["binding"]) != (pair_id, phase, order, binding)
            or not valid_time(pair["gpu_wall_ms"])):
        raise ValueError(f"source pair binding differs: {pair_id}")
    if "execution_id" in binding and "candidate" in order:
        info = pair["execution"]
        if (not valid_time(info["warmup_ms"]) or info["warmup_ms"] > pair["gpu_wall_ms"]
                or any(type(info[k]) is not int or info[k] < 0 for k in ("graphs", "dispatches"))):
            raise ValueError("invalid measured backend counters")
    elif "execution" in pair:
        raise ValueError("unexpected compiler counters")
    verify_pair_samples(pair, samples, pair_id)
    if ("interval" in binding) != ("host_ms" in pair):
        raise ValueError("measurement clocks differ from protocol")
    if "interval" in binding:
        verify_intervals(pair, binding["interval"]["calls_per_sample"])
    if "arms" in binding:
        expected = [arm_record([binding, pair_id], j, binding["arms"][role]["symbol"],
                               binding["arms"][role]["binary"], 1, binding["calls_per_arm"], pair["samples_ms"][j])
                    for j, role in enumerate(order)]
        if fingerprint(pair.get("arms")) != fingerprint(expected):
            raise ValueError("direct kernel dispatch or samples differ")


def verify_bound_pair(bundle, name, pair, scheduled, binding, samples):
    filename, phase, order = scheduled
    pair_id = f"{binding['candidate_id']}/{filename}"
    if (pair["evidence"] != name or {key: value for key, value in pair.items() if key != "evidence"} !=
            read_checkpoint(bundle / name, fingerprint([fingerprint(binding), pair_id, order]))):
        raise ValueError(f"source pair binding differs: {name}")
    verify_pair_record(pair, pair_id, phase, order, binding, samples)


def verify_measurements(bundle, result, binding, settings, files, *, folder="", quality=False, label=None):
    label = label or binding["scenario"]
    schedule = pair_schedule(label, settings["rounds"])
    for pair, scheduled in zip(result["pairs"], schedule, strict=True):
        name = f"{folder}pairs/{scheduled[0]}.json"
        verify_bound_pair(bundle, name, pair, scheduled, binding, settings["samples"])
        files.add(name)
    stats = paired_statistics(result["pairs"], quality=quality)
    if any(result.get(key) != value for key, value in stats.items()):
        raise ValueError(f"source statistics differ: {folder}{label}")
    return stats


def verify_check(case, check, inputs):
    if check["passed"] is False:
        if not check.get("reason") or "max_abs_error" in check:
            raise ValueError("invalid correctness failure")
        return
    error = check["max_abs_error"]
    if (check["passed"] is not True or any(check[k] != inputs[k] for k in ("atol", "rtol"))
            or type(error) not in (float, int) or not math.isfinite(error) or error < 0):
        raise ValueError("invalid correctness record")
    if "tuple" not in case.get("capture", {}).get("output", {}):
        return
    errors = check.get("output_max_abs_errors", ())
    if (len(errors) != 2 or any(type(error) not in (int, float) or not math.isfinite(error) or error < 0 for error in errors)
            or max(errors) != check["max_abs_error"]):
        raise ValueError(f"per-output errors differ: {case['name']}")
