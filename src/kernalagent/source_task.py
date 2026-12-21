"""Checkpointed optimization of trusted CUDA source, with paired whole-entry measurements."""

import difflib
import hashlib
import json
import math
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

from .decision import CallJournal
from .experiment import load_object, save_result, save_text
from .model_api import ChatBackend, model_settings
from .pair import execution_lock, fingerprint
from .portfolio import CONNECTION_FIELDS, sha256, verify_manifest
from .quality import qualify
from .rounds import NOISE_MULTIPLIER, evaluate
from .source_rules import find_rewrites, parse_entry, rewrite_source, validate_source_filename
from .source_runtime import (InvalidInput, OutputMismatch, check_reference, checked_call, compare_outputs, compare_result, guard, input_failure, inputs_for, load_entry,
                             measure_entry, profile_entry, validate_inputs)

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

    from .benchmark import driver_version

    torch.set_float32_matmul_precision("highest")
    return {"device": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "driver": driver_version(), "matmul_precision": torch.get_float32_matmul_precision()}


def audit_call(journal, turn, role, settings, prompt, payload, validate, *, backend=None):
    # Scenario names are local search policy, not backend configuration.
    public = {k: v for k, v in settings.items() if k not in ("holdouts", "visible_only")}
    call = journal.call(turn, role, public, backend if backend is not None else ChatBackend(), prompt, payload, validate)
    return public_audit(call)


def public_audit(call):
    # Diagnostic data is restricted to identifiers and validated structured output.
    return {key: value for key, value in call.items() if key != "raw_reply" and key not in CONNECTION_FIELDS}


def discover_candidates(rewrites, profiles, syntax, entry, scenarios):
    _, fn = parse_entry(syntax, entry)
    parameters = [arg.arg for arg in (*fn.args.posonlyargs, *fn.args.args)]
    allowed, rejected = [], []
    for rewrite in rewrites:
        reason = guard(rewrite, parameters, scenarios)
        regions = [(rewrite.first, rewrite.last)]
        if rewrite.helper_lines:
            regions.append(rewrite.helper_lines)
        relevant = [row for profile in profiles for row in profile["rows"] if row["line"] is not None and (row["cuda_us"] or 0) > 0
                    and any(start <= row["line"] <= end for start, end in regions)]
        if reason or not relevant:
            rejected.append({"id": rewrite.id, "reason": reason or "no measured CUDA hotspot at these lines"})
            continue
        by_case = {}
        for profile in profiles:
            rows = [row for row in relevant if row["id"].startswith(profile["name"] + "/")]
            if "graph" in profile:
                ids = {i for row in rows for i in row["activity_ids"]}
                by_case[profile["name"]] = sum(profile["activities"][i]["duration_us"] for i in sorted(ids))
            else:
                by_case[profile["name"]] = sum(row["cuda_us"] for row in rows)
        allowed.append({"id": rewrite.id, "strategy": rewrite.rule, "lines": [rewrite.first, rewrite.last],
                        "cuda_us": sum(by_case.values()) if any("graph" in p for p in profiles) else sum(row["cuda_us"] for row in relevant), "evidence": [row["id"] for row in relevant],
                        "cuda_us_by_case": by_case,
                        "applicability": {"arguments": list(rewrite.arguments), "scale": rewrite.scale,
                                          "contract": {"softmax": "last axis, floating-point input",
                                                       "sdpa": "contiguous B/H/L/D, no mask, noncausal, no dropout, matching heads and dtype",
                                                       "rms_norm": "last axis, FP32 reduction, captured positive epsilon, cast-back before the original weight",
                                                       "llama_gqa": "FP16 GQA inference, additive mask, group-aligned query heads, no dropout"}[rewrite.rule],
                                          "scenarios": [case["name"] for case in scenarios]},
                        "top_hotspots": [{key: row[key] for key in ("id", "operator", "line", "cuda_us")}
                                         for row in sorted(relevant, key=lambda row: -row["cuda_us"])[:3]]})
    allowed.sort(key=lambda choice: (-choice["cuda_us"], choice["id"]))
    unsupported = [row["id"] for profile in profiles for row in profile["rows"] if "masked_fill" in row["operator"]]
    unmatched = ("measured masked_fill changes attention semantics; the unmasked SDPA rule is inapplicable" if unsupported else
                 "no measured region matches a supported rewrite (masked, causal, dropout and custom expressions are preserved)")
    return {"eligible": allowed, "rejected": rejected, "selected": allowed[0]["id"] if allowed else None,
              "reason": "highest measured CUDA time among eligible regions" if allowed else unmatched,
              "unmatched_evidence": unsupported, "audit": None}


def select_candidate(rewrites, profiles, syntax, entry, settings, journal, goal):
    result = discover_candidates(rewrites, profiles, syntax, entry, settings["inputs"]["scenarios"])
    allowed = result["eligible"]
    if allowed and settings["model"]["mode"] != "rules":
        def validate(content):
            if not isinstance(content, dict) or set(content) != {"candidate_id", "evidence"}:
                raise ValueError("invalid source planner response")
            chosen = next((row for row in allowed if row["id"] == content["candidate_id"]), None)
            refs = content["evidence"]
            if not chosen or not isinstance(refs, list) or not refs or not all(ref in chosen["evidence"] for ref in refs):
                raise ValueError("planner selection or source evidence does not match an eligible region")
            return content

        call = audit_call(journal, 1, "planner", settings["model"],
                          'Choose one measured region. Return JSON with candidate_id and evidence (a non-empty array of IDs from that region).',
                          {"goal": goal, "eligible": allowed}, validate)
        result["audit"] = call
        if call["status"] == "validated":
            choice = next(row for row in allowed if row["id"] == call["output"]["candidate_id"])
            top = choice["top_hotspots"][0]
            result.update(selected=choice["id"], reason=f"planner selected a compatible rewrite covering {top['operator']} at line {top['line']}")
    return result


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
    return [pair for result in trial["measurements"].values() for pair in result["pairs"]] + trial.get("discarded_pairs", [])


def measure_pairs(directory, name, functions, inputs, settings, context, progress, *, measure=measure_entry, binding=None,
                  compare=True, quality=False, compiled=None):
    rounds, reused = [], 0
    roles = ("baseline", "candidate") if compare else tuple(functions)
    for filename, phase, order in pair_schedule(name, settings["rounds"], aa_roles=roles, compare=compare):
        pair_id = f"{binding['candidate_id']}/{filename}" if binding is not None else filename

        def benchmark():
            obj = compiled if "candidate" in order else None
            started = perf_counter()
            execution = {}
            if obj is not None:
                before = obj.calls
                costs = {"warmup_ms": 0.0}
                samples = [measure(functions[role] if role == "baseline" else obj.fn, inputs, settings, costs=costs)
                           for role in order]
                execution = dict(dispatches=obj.calls-before, graphs=obj.graphs, **costs)
            else:
                samples = [measure(functions[role], inputs, settings) for role in order]
            result = {"id": pair_id, "phase": phase, "order": order, "samples_ms": samples,
                      "medians_ms": [median(row) for row in samples]}
            if execution:
                result["execution"] = execution
            if binding is not None:
                result.update(binding=binding, gpu_wall_ms=(perf_counter() - started) * 1000)
            return result

        path = directory / "pairs" / f"{filename}.json"
        record, cached_pair = cached(path, fingerprint([context, pair_id, order]), benchmark)
        if cached_pair and binding is not None and "samples" in settings:
            verify_pair_record(record, pair_id, phase, order, binding, settings["samples"])
        rounds.append({**record, "evidence": path.relative_to(directory).as_posix()})
        reused += int(cached_pair)
        progress(pair_id, cached_pair)
    stats = paired_statistics(rounds, quality=quality) if compare else {"threshold_ms": aa_threshold(rounds)}
    return {**stats, "pairs": rounds, "reused_pairs": reused}


def all_faster(timings):
    return bool(timings) and all(row["verdict"] == FASTER for row in timings.values())


def review_results(settings, journal, correctness, timings, candidate):
    if settings["mode"] not in ("adaptive", "planner+reviewer"):
        return None
    facts = {f"correctness/{name}": result for name, result in correctness.items()}
    facts.update({f"performance/{name}": {k: v for k, v in result.items() if k != "pairs"} for name, result in timings.items()})

    def validate(content):
        if (not isinstance(content, dict) or set(content) != {"verdict", "evidence"} or
            content["verdict"] not in ("accept", "reject") or not isinstance(content["evidence"], list)
            or not content["evidence"] or not all(isinstance(value, str) and value in facts for value in content["evidence"])):
            raise ValueError("review must cite a measured correctness or performance fact")
        if content["verdict"] == "accept" and not all_faster(timings):
            raise ValueError("review acceptance conflicts with correctness or whole-entry performance")
        return content

    return audit_call(journal, 2, "reviewer", settings,
                      'Review correctness and whole-function performance. Return JSON with verdict (accept or reject) and evidence (non-empty list of provided fact IDs). Reject if correctness fails or any measured speedup is inconclusive.',
                      {"candidate": candidate, "facts": facts}, validate)


def report_heading(summary):
    recommendation = "推荐补丁" if summary["recommended"] else "保留原实现"
    if "deployment" in summary:
        recommendation = "推荐按执行说明使用 Inductor"
    return ["# 源码优化实验", "", f"入口 `{summary['entry']}`。{recommendation}。{summary['reason']}", "",
            "最终计时使用整段入口函数的无追踪 CUDA Events，A/B 每轮执行顺序交替。", ""]


def write_report(directory, summary):
    lines = report_heading(summary) + ["| 输入 | 正确性 | 原实现中位数 µs | 候选中位数 µs | A/A 阈值 µs | 配对加速比 | 整段判定 |",
                                      "|---|---|---:|---:|---:|---:|---|"]
    for case in summary["inputs"]["scenarios"]:
        name = case["name"]
        checks, timing = summary["correctness"].get(name), summary["measurements"].get(name)
        good = "通过" if checks and checks["passed"] else "失败" if checks else "未生成候选"
        metrics = (f"{timing['baseline_ms']*1000:.3f} | {timing['candidate_ms']*1000:.3f} | "
                   f"{timing['threshold_ms']*1000:.3f} | {timing['speedup']:.3f}× | {timing['verdict']}"
                   if timing else "— | — | — | — | —")
        lines.append(f"| {name} | {good} | {metrics} |")
    for name, checks in summary["correctness"].items():
        if not checks["passed"]:
            lines.extend(["", f"`{name}` 校验失败。{checks['reason'].splitlines()[0]}"])
    lines.extend(["", "[热点与源码行](profile.json) · [策略与 Agent 审查](summary.json) · [输入规格](input-spec.json)"])
    if summary["selected"]:
        lines.append("[候选代码](candidate.py) · [Unified diff](patch.diff)")
    save_text(directory / "report.md", "\n".join(lines) + "\n")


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
            from .source_runtime import alternatives, snapshot_output, tensor_case, witness_indices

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


def save_candidate(folder, job, source, code):
    path = folder / "candidate.py"
    freeze_text(path, code)
    freeze_text(folder / "patch.diff", git_diff_without_final_newline(source, code, job["filename"]))
    return load_entry(code, path, job["entry"]), sha256(path)


def legacy_context(record, runtime):
    return fingerprint({"source": record["source_sha256"], "inputs": record["inputs_sha256"], "runtime": runtime,
                        "entry": record["entry"], "contract": 1})


def run_source(directory, job, source_path, inputs_path, *, measure=measure_entry):
    if job.get("search_version") == 2:
        from .source_search import run_source_search

        if job.get("intake"):
            from .source_intake import prepare

            try:
                job = prepare(directory, job, source_path, inputs_path)
            except (ValueError, MemoryError) as error:
                raise InvalidInput(str(error)) from error
        return run_source_search(directory, job, source_path, inputs_path, measure=measure)
    import torch

    directory.mkdir(parents=True, exist_ok=True)
    source, inputs_text, _, settings = read_source_job(job, source_path, inputs_path)
    if not torch.cuda.is_available():
        raise ValueError("CUDA is required for source measurement")
    metadata = sysinfo()
    context = legacy_context(job, metadata)
    progress_path = directory / "progress.json"
    completed = reused = 0
    previous = load_object(progress_path)["completed_pairs"] if progress_path.is_file() else 0

    def progress(stage, pair=None, reused_pair=False):
        nonlocal completed, reused
        completed += int(pair is not None)
        reused += int(reused_pair)
        save_result(progress_path, {"stage": stage, "completed_pairs": max(previous, completed), "reused_pairs": reused,
                                   "total_pairs": len(settings["scenarios"]) * settings["rounds"] * 3,
                                   "pending_pair": pair})

    with execution_lock(directory / "optimization.lock"), execution_lock(Path.home() / ".kernalagent/gpu-benchmark.lock"), torch.no_grad():
        progress("profiling")
        save_result(directory / "inputs.json", settings)
        journal = CallJournal(directory / "journal.sqlite3", job["run_id"])
        model = model_settings(job["mode"], timeout=75, max_tokens=512)
        cases = [(case, *inputs_for(case)) for case in settings["scenarios"]]
        baseline, profiles = profile_baseline(directory, job, source, inputs_text, context, cases, settings)
        possibilities = find_rewrites(source, job["entry"])
        progress("selecting")
        selection, _ = cached(directory / "selection.json", context, lambda: select_candidate(
            possibilities, profiles, source, job["entry"], {"inputs": settings, "model": model}, journal, job["goal"]))
        selected = selection["selected"]
        correctness, timings, review = {}, {}, None
        reason = selection["reason"]
        if selected:
            rewrite = next(item for item in possibilities if item.id == selected)
            code = rewrite_source(source, job["entry"], rewrite)
            candidate, code_hash = save_candidate(directory, job, source, code)
            scope = fingerprint([context, selected, code_hash])
            progress("checking")
            for case, inputs, _ in cases:
                correctness[case["name"]], _ = cached(directory / f"check-{case['name']}.json", scope,
                                                       lambda: check_candidate(baseline, candidate, inputs, settings))
            if all(item["passed"] for item in correctness.values()):
                progress("benchmarking")
                for case, inputs, _ in cases:
                    timings[case["name"]] = measure_pairs(directory, case["name"], {"baseline": baseline, "candidate": candidate},
                                                          inputs, settings, scope,
                                                          lambda key, reused_pair: progress("benchmarking", key, reused_pair), measure=measure)
                reason = ("all whole-entry comparisons beat their measured A/A thresholds" if
                          all_faster(timings) else
                          "whole-entry gains are weaker than the measured noise or the candidate is slower in at least one case")
            else:
                reason = "candidate failed correctness or side-effect checks; performance was not measured"
            progress("reviewing")
            applicability = {"id": selected, "lines": [rewrite.first, rewrite.last],
                             "tested_inputs": settings["scenarios"], "scale": rewrite.scale,
                             "contract": ("last axis, floating-point input" if rewrite.rule == "softmax" else
                                          "contiguous B/H/L/D, no mask, noncausal, no dropout, matching heads and dtype")}
            review, _ = cached(directory / "review.json", scope, lambda: review_results(model, journal, correctness, timings, applicability))
        veto = review and review["status"] == "validated" and review["output"]["verdict"] == "reject"
        summary = {"run_id": job["run_id"], "entry": job["entry"], "filename": job["filename"],
                   "source_sha256": job["source_sha256"],
                   "inputs_sha256": job["inputs_sha256"], "inputs": settings, "runtime": metadata,
                   "selected": selected, "selection": selection, "review": review, "correctness": correctness,
                   "measurements": timings, "completed_pairs": completed, "reused_pairs": reused,
                   "recommended": all_faster(timings) and not veto,
                   "reason": "validated reviewer requested retaining the original" if veto else reason}
        write_report(directory, summary)
        save_result(directory / "summary.json", summary)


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
            or not math.isfinite(pair["gpu_wall_ms"]) or pair["gpu_wall_ms"] < 0):
        raise ValueError(f"source pair binding differs: {pair_id}")
    if "execution_id" in binding and "candidate" in order:
        info = pair["execution"]
        if (type(info["warmup_ms"]) not in (float, int) or not math.isfinite(info["warmup_ms"]) or not 0 <= info["warmup_ms"] <= pair["gpu_wall_ms"]
                or any(type(info[k]) is not int or info[k] < 0 for k in ("graphs", "dispatches"))):
            raise ValueError("invalid measured backend counters")
    elif "execution" in pair:
        raise ValueError("unexpected compiler counters")
    verify_pair_samples(pair, samples, pair_id)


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


@contextmanager
def open_source_evidence(path):
    with TemporaryDirectory(prefix="ka-source-") as temporary, ZipFile(path) as package:
        folder = Path(temporary)
        package.extractall(folder)
        yield folder, verify_source_evidence(folder)


def verify_source_evidence(bundle):
    bundle = bundle.resolve()
    names = verify_manifest(bundle)
    summary = load_object(bundle / "summary.json")
    for path, key in (("original.py", "source_sha256"), ("input-spec.json", "inputs_sha256")):
        if sha256(bundle / path) != summary[key]:
            raise ValueError(f"sealed input fingerprint differs: {path}")
    if summary.get("search_version") == 2:
        from .source_search import verify_search

        return verify_search(bundle, summary, names)
    if "timing_comparison" in summary:
        from .source_timing_study import verify_timing_run

        return verify_timing_run(bundle, summary, names)
    # V1 pairs identify the measured code through the checkpoint scope, without a binding field.
    context = legacy_context(summary, summary["runtime"])
    selection = read_checkpoint(bundle / "selection.json", context)
    selected = selection["selected"]
    if selection != summary["selection"] or selected != summary["selected"]:
        raise ValueError("legacy selection differs from the sealed choice")
    measurements = summary["measurements"]
    if selected:
        source = (bundle / "original.py").read_bytes().decode()
        rewrite = next((r for r in find_rewrites(source, summary["entry"]) if r.id == selected), None)
        if not rewrite:
            raise ValueError("legacy source rule does not match the selected rewrite")
        code = rewrite_source(source, summary["entry"], rewrite)
        digest = verify_candidate_files(bundle, source, code, summary.get("filename"))
        scope = fingerprint([context, selected, digest])
    elif measurements or {"candidate.py", "patch.diff"} & names:
        raise ValueError("legacy evidence has artifacts without a selected rewrite")
    pair_names = set()
    for label, result in measurements.items():
        schedule = pair_schedule(label, summary["inputs"]["rounds"])
        for expected, (pair_id, phase, order) in zip(result["pairs"], schedule, strict=True):
            name = f"pairs/{pair_id}.json"
            pair = read_checkpoint(bundle / name, fingerprint([scope, pair_id, order]))
            if (pair["id"], pair["phase"], pair["order"]) != (pair_id, phase, order) or expected != {**pair, "evidence": name}:
                raise ValueError(f"committed pair differs: {name}")
            verify_pair_samples(pair, summary["inputs"]["samples"], name)
            pair_names.add(name)
        stats = paired_statistics(result["pairs"])
        if any(result[key] != value for key, value in stats.items()):
            raise ValueError(f"whole-function statistics differ: {label}")
    count = len(pair_names)
    if count != summary["completed_pairs"] or pair_names != {name for name in names if name.startswith("pairs/")}:
        raise ValueError("counted pairs differ from source evidence")
    review = summary["review"]
    vetoed = review and review["status"] == "validated" and review["output"]["verdict"] == "reject"
    recommended = all_faster(measurements) and not vetoed and all(summary["correctness"][label]["passed"] for label in measurements)
    if recommended != summary["recommended"]:
        raise ValueError("recommended patch differs from correctness, comparisons or audit")
    return {"run_id": summary["run_id"], "pairs": count, "verified_files": len(names), "recommended": summary["recommended"]}
