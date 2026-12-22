"""Resume pre-search, single-candidate source tasks under their original contract."""

from pathlib import Path

from kernalagent.agent.decision import CallJournal, audit_call
from kernalagent.agent.model_api import model_settings
from kernalagent.benchmarking.experiment import load_object, save_result
from kernalagent.benchmarking.pair import execution_lock, fingerprint
from kernalagent.evidence.report import write_report
from kernalagent.optimization.catalog import discover_candidates
from kernalagent.optimization.rules import find_rewrites, rewrite_source
from kernalagent.runtime.inputs import inputs_for
from kernalagent.runtime.trials import (all_faster, cached, check_candidate, legacy_context, measure_pairs,
                                       profile_baseline, read_source_job, save_candidate, sysinfo)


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


def run_legacy(directory, job, source_path, inputs_path, *, measure):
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
