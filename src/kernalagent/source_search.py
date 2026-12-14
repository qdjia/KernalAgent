"""Budgeted one-site source search and its portable evidence format."""

import math
from pathlib import Path
from statistics import median
from time import perf_counter

from .decision import CallJournal, call_metrics
from .experiment import load_object, save_result, save_text
from .model_api import model_settings
from .pair import execution_lock, fingerprint
from .portfolio import sha256
from .source_graph import VERSION, analyze, ranking
from .source_graph_report import graph_lines, graph_report
from .source_rules import find_rewrites, rewrite_source
from .source_replay import captured_digests
from .source_runtime import materialize_cases, validate_inputs
from .source_task import (FASTER, all_faster, audit_call, cached, check_candidate, discover_candidates,
                          measure_pairs, profile_baseline, read_checkpoint, read_source_job, report_heading,
                          save_candidate, sysinfo, verify_candidate_files, verify_measurements)
from .source_proposals import apply_proposal, proposal_decision, propose, visible_evidence
from .source_execution import execution_comparison, execution_facts, revision_seed

SLOWER = "候选更慢"
METRIC = "max_min_scene_median_speedup"


def search_limits(settings, max_candidates, pair_budget):
    pairs_per_candidate = 3 * settings["rounds"] * len(settings["scenarios"])
    if type(max_candidates) is not int or not 1 <= max_candidates <= 16:
        raise ValueError("candidate limit must be an integer between 1 and 16")
    budget = pairs_per_candidate * max_candidates if pair_budget is None else pair_budget
    if type(budget) is not int or not 0 <= budget <= 3072:
        raise ValueError("pair budget must be an integer between 0 and 3072")
    return {"max_candidates": max_candidates, "pair_budget": budget, "pairs_per_candidate": pairs_per_candidate,
            "metric": METRIC}


def score(correctness, measurements):
    if not correctness or not all(check["passed"] for check in correctness.values()):
        return None, "correctness_failed"
    for row in measurements.values():
        if "quality" in row and row["quality"]["status"] != "stable":
            return None, "measurement_" + row["quality"]["status"]
    if any(result["verdict"] == SLOWER for result in measurements.values()):
        return None, "regression"
    if correctness.keys() != measurements.keys() or not all_faster(measurements):
        return None, "within_noise"
    return min(row["speedup"] for row in measurements.values()), "passed"


def trial_pairs(trial):
    return [pair for result in trial["measurements"].values() for pair in result["pairs"]]


def search_costs(attempts, choices, review, intake=None):
    pairs = [pair for trial in attempts for pair in trial_pairs(trial)]
    planner = [{**item["audit"], "action_changed": item["changed_order"]} for item in choices if item["audit"]]
    reviewer = [{**review["audit"], "conclusion_changed": bool(review["withheld"])}] if review["audit"] else []
    assistance = [intake["audit"]] if intake and intake["request"]["version"] >= 2 and intake["audit"] else []
    return {"candidate_attempts": len(attempts), "gpu_pairs": len(pairs), "gpu_wall_ms": sum(pair["gpu_wall_ms"] for pair in pairs),
            **({"input_assistance": call_metrics(assistance)} if assistance else {}),
            "models": call_metrics(assistance + planner + reviewer), "planner": call_metrics(planner), "reviewer": call_metrics(reviewer)}


def choose(remaining, previous, goal, budget, settings, journal, turn, backend):
    first = remaining[0]
    decision = {"candidate_id": first["id"], "reason": "highest_measured_hotspot", "audit": None,
                "evidence": [first["top_hotspots"][0]["id"]], "legal": [row["id"] for row in remaining], "changed_order": False}
    if first.get("opportunities"):
        decision.update(reason="ranked_opportunity", opportunities=first["opportunities"])
    if len(remaining) == 1 or settings["mode"] == "rules":
        if len(remaining) == 1:
            decision["reason"] = "only_legal_candidate"
        return decision

    visible_only = settings.get("visible_only")
    previous_facts = {} if visible_only or settings.get("holdouts") else {f"attempt/{trial['candidate_id']}": trial["outcome"] for trial in previous}
    candidates = []
    for row in remaining:
        item = {key: row[key] for key in ("id", "strategy", "lines", "cuda_us_by_case", "top_hotspots")}
        if visible_only:
            item["cuda_us_by_case"] = {"visible": row["cuda_us_by_case"]["visible"]}
            item["top_hotspots"] = [fact for fact in row["top_hotspots"] if fact["id"].startswith("visible/")]
        item["fact_ids"] = [ref for ref in row["evidence"] if not visible_only or ref.startswith("visible/")]
        if row.get("opportunities"):
            item["opportunities"] = row["opportunities"][:3]
        candidates.append(item)

    def validate(content):
        if isinstance(content, dict) and set(content) == {"candidate_id", "fact_id"}:
            content = {"candidate_id": content["candidate_id"], "evidence": [content["fact_id"]]}
        if not isinstance(content, dict) or set(content) != {"candidate_id", "evidence"}:
            raise ValueError("planner must return a candidate and exact fact ID")
        selected = next((item for item in candidates if item["id"] == content["candidate_id"]), None)
        refs = content["evidence"]
        if (selected is None or not isinstance(refs, list) or not refs or
                not all(isinstance(ref, str) and (ref in selected["fact_ids"] or ref in previous_facts) for ref in refs) or
                not any(ref in selected["fact_ids"] for ref in refs)):
            raise ValueError("planner cited irrelevant evidence or a candidate outside the remaining legal set")
        return content

    payload = {"goal": goal, "remaining_pair_budget": budget, "previous_results": previous_facts, "candidates": candidates}
    decision["audit"] = audit_call(journal, turn, "planner", settings,
                                  "Choose the first single-site optimization to measure given the goal, scenario hotspots and budget. "
                                  'Output only {"candidate_id":"<id>","fact_id":"<fact_id>"}. Copy one exact string '
                                  "from the selected candidate's fact_ids. No explanation or extra text in the strings.",
                                  payload, validate, backend=backend)
    if decision["audit"]["status"] == "validated":
        output = decision["audit"]["output"]
        decision.update(**output, reason="model_selected", changed_order=output["candidate_id"] != first["id"])
        selected = next(item for item in remaining if item["id"] == output["candidate_id"])
        if "opportunities" in selected:
            decision["opportunities"] = selected["opportunities"]
    else:
        decision["reason"] = "model_fallback_hotspot_order"
    return decision


def ends_search(trial, proposals):
    return trial["outcome"].startswith("measurement_") or (bool(proposals) and trial["outcome"] == "passed")


def podium(attempts):
    if attempts and attempts[-1]["outcome"].startswith("measurement_"):
        return []
    return sorted((row for row in attempts if row["score"] is not None), key=lambda row: (-row["score"], row["candidate_id"]))


def stop_reason(catalog, remaining, attempts, limits):
    if attempts and attempts[-1]["outcome"].startswith("measurement_"):
        return attempts[-1]["outcome"]
    if not catalog["eligible"]:
        return "no_eligible_candidate"
    if not remaining:
        return "all_candidates_attempted"
    if len(attempts) >= limits["max_candidates"]:
        return "candidate_limit"
    return "pair_budget"


def ranking_noise(trial):
    worst = min(trial["measurements"].values(), key=lambda result: result["speedup"])
    return worst["threshold_ms"] / worst["candidate_ms"]


def review_podium(ranked, goal, mode, settings, journal, backend):
    best = ranked[0] if ranked else None
    if not best:
        return {"reason": "no_candidate_passed", "audit": None, "withheld": None}
    close = any(median(result["deltas_ms"]) <= 2 * result["threshold_ms"] for result in best["measurements"].values())
    contested = len(ranked) > 1 and best["score"] - ranked[1]["score"] <= ranking_noise(best) + ranking_noise(ranked[1])
    reason = "close_to_noise_gate" if close else "competing_passing_candidates" if contested else "clear_winner"
    result = {"reason": reason, "audit": None, "withheld": None}
    if reason == "clear_winner" or mode not in ("adaptive", "planner+reviewer"):
        if mode not in ("adaptive", "planner+reviewer"):
            result["reason"] = "review_disabled"
        return result

    def observations(item):
        return {f"performance/{item['candidate_id']}/{name}": {key: row[key] for key in ("speedup", "deltas_ms", "threshold_ms", "verdict")}
                for name, row in item["measurements"].items()}

    winner_facts = observations(best)
    facts = {ref: value for item in ranked[:2] for ref, value in observations(item).items()}

    def validate(content):
        if isinstance(content, dict) and set(content) == {"verdict", "fact_id"}:
            content = {"verdict": content["verdict"], "evidence": [content["fact_id"]]}
        if (not isinstance(content, dict) or set(content) != {"verdict", "evidence"} or
                content["verdict"] not in ("accept", "reject") or not isinstance(content["evidence"], list) or
                not all(isinstance(ref, str) and ref in facts for ref in content["evidence"]) or
                not any(ref in winner_facts for ref in content["evidence"])):
            raise ValueError("review must cite a measured result for the proposed candidate")
        return content

    call = audit_call(journal, 1, "reviewer", settings,
                      'Review the proposed CUDA patch. Reply only {"verdict":"accept or reject","fact_id":"<fact_id>"}. '
                      "Copy exactly one string from proposed_fact_ids; no explanation in the string. "
                      "Accept if the cited performance supports the recommendation. Reject only to withhold it given the cited result.",
                      {"goal": goal, "trigger": reason, "proposed": best["candidate_id"], "ranking_metric": METRIC,
                       "proposed_fact_ids": list(winner_facts), "facts": facts},
                      validate, backend=backend)
    result["audit"] = call
    if call["status"] == "validated" and call["output"]["verdict"] == "reject":
        result["withheld"] = best["candidate_id"]
    return result


def search(directory, catalog, limits, settings, goal, context, journal, attempt, progress, *, backend=None, propose_candidate=None):
    attempts, choices = [], []
    remaining = list(catalog["eligible"])
    budget = limits["pair_budget"]
    while remaining and len(attempts) < limits["max_candidates"] and budget >= limits["pairs_per_candidate"]:
        number = len(attempts) + 1
        folder = directory / "trials" / f"{number:02d}"
        turn_identity = fingerprint([context, number, budget, [row["candidate_id"] for row in attempts]])
        progress("selecting", None, attempts)
        action, _ = cached(folder / "choice.json", turn_identity, lambda: (
            propose_candidate(remaining[0]["id"], attempts, choices, number) if propose_candidate else
            choose(remaining, attempts, goal, budget, settings, journal, number, backend)))
        candidate = next(row for row in remaining if row["id"] == action["candidate_id"])
        progress("checking", candidate["id"], attempts)
        trial, _ = cached(folder / "attempt.json", fingerprint([turn_identity, candidate["id"]]),
                          lambda: attempt(folder, candidate | ({"proposal": action["proposal"], "keep": action.get("keep_original")} if propose_candidate else {}),
                                          lambda stage: progress(stage, candidate["id"], attempts)))
        budget -= len(trial_pairs(trial))
        remaining.remove(candidate)
        attempts.append(trial)
        choices.append(action)
        if ends_search(trial, propose_candidate):
            remaining.clear()
    stop = stop_reason(catalog, remaining, attempts, limits)
    progress("reviewing", None, attempts)
    ranked = podium(attempts)

    def review_visible():
        hidden = settings.get("holdouts")
        if not hidden or not ranked:
            return review_podium(ranked, goal, settings["mode"], settings, journal, backend)
        # Recompute the trigger and ordering without holdout outcomes, including
        # candidates that only failed on a private measurement.
        visible = []
        for trial in attempts:
            results = {k: v for k, v in trial["measurements"].items() if k not in hidden}
            checks = {k: v for k, v in trial["correctness"].items() if k not in hidden}
            value, outcome = score(checks, results)
            visible.append(dict(trial, measurements=results, score=value, outcome=outcome))
        public = podium(visible)
        if not public or public[0]["candidate_id"] != ranked[0]["candidate_id"]:
            return {"reason": "private_selection", "audit": None, "withheld": None}
        return review_podium(public, goal, settings["mode"], settings, journal, backend)

    review, _ = cached(directory / "final-review.json", fingerprint([context, attempts, stop]),
                       review_visible)
    # Withholding a winner preserves the original. The reviewer only assessed the proposed winner.
    winner = ranked[0] if ranked and not review["withheld"] else None
    return {"attempts": attempts, "choices": choices, "review": review, "stop": stop, "remaining_budget": budget,
            "selected": winner["candidate_id"] if winner else None}


def proposal_catalog(rule_catalog, plan, limit):
    if not plan:
        return rule_catalog
    if rule_catalog["eligible"]:
        raise ValueError("model proposal mode is for entries without an applicable rule")
    frozen = plan["frozen"]
    ids = [frozen["candidate_id"]] if frozen else ["proposal-2"] if plan.get("revision_seed") else [f"proposal-{index}" for index in range(1, limit + 1)]
    return {**rule_catalog, "eligible": [{"id": candidate_id, "strategy": "model"} for candidate_id in ids],
            "reason": "model proposals from visible profiling evidence"}


def search_catalog(plan, rewrites, profiles, source, scenarios):
    proposal = plan.get("proposal")
    version = plan.get("graph_version")
    if "graph_version" in plan and (type(version) is not int or version not in (1, VERSION)):
        raise ValueError("unknown graph evidence version")
    holdouts = (proposal or plan).get("holdouts", [])
    if "input_digests" in plan:
        holdouts = ["selection"]
    visible = [p for p in profiles if not version or p["name"] not in holdouts]
    try:
        catalog = discover_candidates(rewrites, visible, source, plan["entry"], scenarios)
        if not version:
            return proposal_catalog(catalog, proposal, plan["limits"]["max_candidates"])
        if any(p.get("graph_version", 1) != version for p in visible):
            raise ValueError("profile and plan graph versions differ")
        eligible = catalog["eligible"]
        cases = {case["name"]: case for case in scenarios}
        lines = source.splitlines()
        graphs = {p["name"]: analyze(p, cases[p["name"]], eligible, lines) for p in visible}
    except (IndexError, KeyError, TypeError, ValueError, RuntimeError) as error:
        raise ValueError(f"source graph evidence ({type(error).__name__}): {error}") from error
    catalog["analysis"] = graphs
    ranked = sorted((item for scene in graphs.values() for item in scene["opportunities"]), key=ranking)
    for candidate in eligible:
        candidate["opportunities"] = [item["id"] for item in ranked if candidate["id"] in item["strategies"]]
    order = {item["id"]: i for i, item in enumerate(ranked)}
    eligible.sort(key=lambda c: order[c["opportunities"][0]] if c["opportunities"] else len(order))
    if eligible and eligible[0]["opportunities"]:
        catalog.update(selected=eligible[0]["id"], reason="highest ranked linked opportunity")
    elif ranked and not eligible:
        catalog["reason"] = "structural opportunities found without an eligible measured rewrite"
    return proposal_catalog(catalog, proposal, plan["limits"]["max_candidates"])


def rejected_trial(candidate_id, folder, *, keep=False):
    return {"candidate_id": candidate_id, "candidate_sha256": None, "folder": folder,
            "correctness": {}, "measurements": {}, "score": None, "outcome": "keep_original" if keep else "proposal_rejected"}


def run_source_search(directory, job, source_path, inputs_path, *, measure, backend=None):
    import torch

    started = perf_counter()
    directory.mkdir(parents=True, exist_ok=True)
    source, inputs_text, raw_inputs, inputs_settings = read_source_job(job, source_path, inputs_path)
    limits = search_limits(inputs_settings, job["max_candidates"], job["budget"])
    proposal_plan = job.get("proposal")
    proposal_strategy = proposal_plan.get("strategy", "legacy") if proposal_plan else "legacy"
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for source measurement")
    with execution_lock(directory / "optimization.lock"), execution_lock(Path.home() / ".kernalagent/gpu-benchmark.lock"), torch.no_grad():
        runtime = sysinfo()
        conditions = {"source_sha256": job["source_sha256"], "inputs_sha256": job["inputs_sha256"], "runtime": runtime,
                      "entry": job["entry"], "mode": job["mode"], "goal": job["goal"], "limits": limits, "contract": 2}
        if job.get("graph_version") and not (proposal_plan or {}).get("revision_seed"):
            conditions["graph_version"] = job["graph_version"]
        if job.get("holdouts"):
            conditions["holdouts"] = job["holdouts"]
        if job.get("quality_version"):
            conditions["quality_version"] = job["quality_version"]
        if proposal_plan:
            conditions["proposal"] = proposal_plan
        independent = "final" in inputs_settings
        if independent:
            from .source_intake import commitments, final_validation

            if "intake_sha256" in job:
                intake = load_object(directory / "intake.json")["result"]
                conditions["intake_sha256"] = job["intake_sha256"]
                conditions["input_digests"] = intake["digests"]
            else:
                conditions["input_digests"] = commitments(inputs_settings)
        context = fingerprint(conditions)
        cached(directory / "plan.json", context, lambda: conditions)
        seed = revision_seed(directory / "seed.zip", proposal_plan, conditions) if proposal_plan and proposal_plan.get("revision_seed") else None
        present = {path.relative_to(directory).as_posix() for path in directory.glob("trials/*/pairs/*.json")}
        committed = set(present)

        def progress(stage, current=None, attempts=()):
            save_result(directory / "progress.json", {"stage": stage, "current_candidate": current, "attempted_candidates": len(attempts),
                        "validated_candidates": [trial["candidate_id"] for trial in podium(attempts)],
                        "completed_pairs": len(committed), "remaining_budget": limits["pair_budget"] - len(committed),
                        "total_pairs": limits["pair_budget"], "reused_pairs": len(present)})

        progress("profiling")
        journal = CallJournal(directory / "journal.sqlite3", job["run_id"])
        model_mode = job["mode"]
        request = job.get("intake", {})
        if request.get("version") == 1 and request["assist"] and model_mode == "planner":
            # Legacy --assist-inputs implicitly enabled planner. Never infer consent on resume.
            model_mode = "rules"
        if proposal_plan and proposal_plan["frozen"]:
            model_mode = "rules"
        elif proposal_plan and model_mode == "rules":
            # A proposal uses the planner endpoint, but replaces ranking in search().
            model_mode = "planner"
        model = model_settings(model_mode, timeout=75, max_tokens=1200 if proposal_plan else 512,
                               planner_calls=limits["max_candidates"] if model_mode != "rules" else 0,
                               reviewer_calls=int(model_mode in ("adaptive", "planner+reviewer")))
        if independent:
            model["visible_only"] = True
        model["holdouts"] = ["selection"] if independent else (proposal_plan or job).get("holdouts", [])
        cases, references = materialize_cases(inputs_settings, raw_inputs)
        if independent and any(digests != conditions["input_digests"][case["name"]] for case, _, digests in cases):
            raise ValueError("materialized inputs differ from frozen probes")
        baseline, profiles = profile_baseline(directory, job, source, inputs_text, context, cases, inputs_settings,
                                              references=references, seed=seed[2] if seed else None)
        del cases, references
        rewrites = {item.id: item for item in find_rewrites(source, job["entry"])}
        catalog = search_catalog(conditions, rewrites.values(), profiles, source, inputs_settings["scenarios"])
        stored, reused = cached(directory / "selection.json", context, lambda: catalog)
        if reused and fingerprint(stored) != fingerprint(catalog):
            raise ValueError("stored selection differs from source graph and profile")
        propose_candidate = None
        if proposal_plan:
            hints = [item for scene in catalog.get("analysis", {}).values() for item in scene["opportunities"]]
            hints.sort(key=ranking)
            facts, layouts = visible_evidence(profiles, inputs_settings, proposal_plan["holdouts"], proposal_plan["frozen"])

            def propose_candidate(slot, previous, choices, turn):
                execution = None
                enabled = proposal_plan.get("execution_feedback")
                saved = directory / previous[-1]["folder"] / "candidate.py" if previous else None
                if seed:
                    trial, choice, _, code = seed
                    previous, choices, turn = [trial], [choice], 2
                    enabled = proposal_plan["revision_seed"]["execution_feedback"]
                    if enabled:
                        saved = directory / "seed-candidate.py"
                        save_text(saved, code)
                if enabled and previous and previous[-1]["outcome"] == "within_noise":
                    execution, _ = cached(directory / "execution.json", context, lambda: execution_comparison(
                        {"baseline": directory / "original.py", "candidate": saved}, job["entry"], inputs_settings,
                        raw_inputs, proposal_plan["holdouts"]))
                return propose(source, job["entry"], job["goal"], previous, choices, slot, proposal_plan, facts, layouts,
                               journal, model, turn, backend, execution=execution, opportunities=hints[:3])

        def attempt(folder, item, update):
            if proposal_plan and item["proposal"] is None:
                return rejected_trial(item["id"], folder.relative_to(directory).as_posix(), keep=item["keep"])
            code = (apply_proposal(source, job["entry"], item["proposal"], facts, strategy=proposal_strategy) if proposal_plan else
                    rewrite_source(source, job["entry"], rewrites[item["id"]]))
            candidate, code_hash = save_candidate(folder, job, source, code)
            cases, _ = materialize_cases(inputs_settings, raw_inputs, include_references=False)
            checks, measurements = {}, {}
            for case, inputs, digests in cases:
                check_id = fingerprint([context, item["id"], code_hash, case["name"], digests])
                checks[case["name"]], _ = cached(folder / f"check-{case['name']}.json", check_id,
                                                lambda: check_candidate(baseline, candidate, inputs, inputs_settings))
            if all(check["passed"] for check in checks.values()):
                update("benchmarking")
                for case, inputs, digests in cases:
                    binding = {"candidate_id": item["id"], "candidate_sha256": code_hash,
                               "input_sha256": digests, "condition_sha256": context, "scenario": case["name"]}

                    def on_pair(pair_id, reused):
                        committed.add((folder / "pairs" / f"{pair_id.split('/', 1)[1]}.json").relative_to(directory).as_posix())
                        update("benchmarking")

                    measurements[case["name"]] = measure_pairs(folder, case["name"], {"baseline": baseline, "candidate": candidate},
                                                               inputs, inputs_settings, fingerprint(binding), on_pair,
                                                               measure=measure, binding=binding, quality="quality_version" in conditions)
                    for pair in measurements[case["name"]]["pairs"]:
                        pair["evidence"] = (folder / pair["evidence"]).relative_to(directory).as_posix()
            value, outcome = score(checks, measurements)
            return {"candidate_id": item["id"], "candidate_sha256": code_hash, "filename": job["filename"],
                    "folder": folder.relative_to(directory).as_posix(),
                    "correctness": checks, "measurements": measurements, "score": value, "outcome": outcome}

        result = search(directory, catalog, limits, model, job["goal"], context, journal, attempt, progress,
                        backend=backend, propose_candidate=propose_candidate)
        attempts = result["attempts"]
        pairs = [pair for item in attempts for pair in trial_pairs(item)]
        if {pair["evidence"] for pair in pairs} != committed:
            raise ValueError("committed pairs differ from the completed candidate attempts")
        winner = next((item for item in attempts if item["candidate_id"] == result["selected"]), None)
        if independent:
            progress("final_validation", result["selected"], attempts)
            if "intake_sha256" in conditions:
                result["intake"] = intake
            result["final_validation"] = final_validation(directory, context, winner, baseline, job["entry"],
                                                          inputs_settings, conditions["input_digests"]["final"])
            if result["final_validation"]["status"] == "failed":
                winner = result["selected"] = None
        if winner:
            for name in ("candidate.py", "patch.diff"):
                save_text(directory / name, (directory / winner["folder"] / name).read_bytes().decode("utf-8"))
        summary = {**result, "search_version": 2, "run_id": job["run_id"], "entry": job["entry"], "source_sha256": job["source_sha256"],
                   "inputs_sha256": job["inputs_sha256"], "inputs": inputs_settings, "runtime": runtime, "limits": limits,
                   "selection": catalog, "correctness": winner["correctness"] if winner else {},
                   "measurements": winner["measurements"] if winner else {}, "recommended": winner is not None,
                   "reason": (f"{winner['candidate_id']} maximized the minimum measured scenario speedup" if winner else
                              "independent final validation failed" if result.get("final_validation", {}).get("status") == "failed" else
                              "review withheld the proposed patch" if result["review"]["withheld"] else
                              result["stop"] if result["stop"].startswith("measurement_") else
                              catalog["reason"] if not catalog["eligible"] else "no attempted candidate passed all acceptance gates"),
                   "completed_pairs": len(pairs), "reused_pairs": len(present),
                   "elapsed_current_process_ms": (perf_counter() - started) * 1000,
                   "costs": search_costs(attempts, result["choices"], result["review"], result.get("intake"))}
        if proposal_plan:
            summary["proposal"] = proposal_plan
        write_search_report(directory, summary)
        verify_search(directory, summary, {path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file()})
        save_result(directory / "summary.json", summary)


def write_search_report(directory, summary):
    lines = report_heading(summary) + ["## 候选搜索", "",
             f"停止原因 `{summary['stop']}`。剩余 {summary['remaining_budget']} 个配对。"
             "排序指标为各场景配对加速比中位数中的最小值，取该指标最高的通过候选。", "",
             "| 次序 | 候选 | 选择依据 | 场景 | 正确性 | 最大绝对误差 | 原实现 µs | 候选 µs | A/A 阈值 µs | 配对加速比 | 场景判定 | 搜索结果 |",
             "|---:|---|---|---|---|---:|---:|---:|---:|---:|---|---|"]
    captures = [case for case in summary["inputs"]["scenarios"] if "capture" in case]
    output_labels = {case["name"]: case["capture"]["workload"]["outputs"] for case in captures if "tuple" in case["capture"]["output"]}
    for number, (choice, attempt) in enumerate(zip(summary["choices"], summary["attempts"], strict=True), 1):
        if attempt["outcome"] in ("proposal_rejected", "keep_original"):
            lines.append(f"| {number} | {attempt['candidate_id']} | 见 choice.json | — | — | — | — | — | — | — | — | {attempt['outcome']} |")
        for name, check in attempt["correctness"].items():
            measurement = attempt["measurements"].get(name)
            latency = " | ".join(f"{measurement[key]*1000:.3f}" for key in ("baseline_ms", "candidate_ms", "threshold_ms")) if measurement else "— | — | —"
            speedup = f"{measurement['speedup']:.3f}× | {measurement['verdict']}" if measurement else "— | —"
            error = f"{check['max_abs_error']:.6g}" if check["passed"] else "—"
            if check["passed"] and output_labels.get(name):
                error = ", ".join(f"{label} `{value:.6g}`" for label, value in
                                  zip(output_labels[name], check["output_max_abs_errors"], strict=True))
            lines.append(f"| {number} | [{attempt['candidate_id']}]({attempt['folder']}/attempt.json) | {choice['reason']} | {name} | "
                         f"{'通过' if check['passed'] else '失败'} | {error} | {latency} | {speedup} | {attempt['outcome']} |")
    if captures or summary["selection"].get("analysis"):
        profiles = load_object(directory / "profile.json")["result"]
    if summary["selection"].get("analysis"):
        lines.extend(["", "## 计算图与优化机会", "", "设备活动按追踪次数归一化，重叠区域不可相加。优化假设须经独立配对验证。", ""])
        lines.extend(graph_lines(graph_report(summary, profiles)))
    if captures:
        references = {row["name"]: row.get("capture_check") for row in profiles}
        for case in captures:
            workload = case["capture"]["workload"]
            reference = references[case["name"]]
            error = f"{reference['max_abs_error']:.6g}"
            if case["name"] in output_labels:
                error = ", ".join(f"{label} `{value:.6g}`" for label, value in
                                  zip(output_labels[case["name"]], reference["output_max_abs_errors"], strict=True))
            inputs = ", ".join(repr(arg["scalar"]) if "scalar" in arg else f"{arg['shape']} {arg['dtype']} stride {arg['stride']}"
                               for arg in case["args"])
            lines.extend(["", f"`{case['name']}` 来源为 {workload['model']} `{workload['revision']}` 第 {workload['layer']} 层 "
                          f"{workload['stage']}。参数为 {inputs}。基线对捕获输出的最大绝对误差为 {error}。"
                          f"[上游算子]({workload['upstream_url']})"])
    lines.extend(["", "[热点与源码行](profile.json) · [输入规格](input-spec.json) · [完整决策和成本](summary.json) · [审查](final-review.json)"])
    if proposal_plan := summary.get("proposal"):
        lines.append("本地选择场景（参与候选验收与选择，模型未获布局、检查结果或计时）为 " +
                     ", ".join(proposal_plan["holdouts"]) + "。")
        if seed := proposal_plan.get("revision_seed"):
            lines.append(f"共同起点为 [{seed['run_id']} / {seed['candidate_id']}](seed.zip)，本次只计修订成本。")
            if seed["execution_feedback"]:
                lines.append("[可见执行追踪](execution.json) 与正式 CUDA Events 样本分别保存。")
        elif (directory / "execution.json").is_file():
            lines.append("[可见执行追踪](execution.json) 与正式 CUDA Events 样本分别保存。")
        for attempt, choice in zip(summary["attempts"], summary["choices"], strict=True):
            link = f"[{attempt['candidate_id']} 封存提案]({attempt['folder']}/choice.json)"
            lines.extend(["", f"{link}。GPU 配对 {len(trial_pairs(attempt))}。"])
            if audit := choice["audit"]:
                tokens = audit["usage"].get("total_tokens", "未提供")
                duration = f"{audit['elapsed_ms']:.1f} ms" if audit["elapsed_ms"] is not None else "未记录"
                lines.append(f"模型调用 {int(audit['attempted'])} 次，{tokens} tokens，耗时 {duration}。")
            if item := choice["proposal"]:
                lines.append(f"[Diff]({attempt['folder']}/patch.diff) · 引用 {', '.join(item['fact_ids'])}")
            else:
                lines.append(choice.get("keep_original") or choice["audit"].get("detail") or choice["audit"]["reason"])
    for trial in summary["attempts"]:
        for label, row in trial["measurements"].items():
            if "quality" in row:
                lines.append(f"- {trial['candidate_id']} / {label} · {row['quality']['status']} · A/A {row['threshold_ms']*1000:.3f} µs")
    if final := summary.get("final_validation"):
        lines.extend(["", "合成张量。visible 可见，selection 仅本地筛选。独立 final 不参与计时、选优或修订。",
                      f"最终验证 {final['status']}。"])
        if intake := summary.get("intake"):
            lines.append(f"输入试运行 {len(intake['attempts'])} 次。[约束、假设与成本](intake.json)")
    if summary["recommended"]:
        lines.append("[推荐候选代码](candidate.py) · [Unified diff](patch.diff)")
    save_text(directory / "report.md", "\n".join(lines) + "\n")


def verify_search(bundle, summary, names):
    def sealed(name, identity=None):
        return read_checkpoint(bundle / name, identity)

    def verify_output_errors(case, check):
        if not check["passed"] or "tuple" not in case.get("capture", {}).get("output", {}):
            return
        errors = check.get("output_max_abs_errors", ())
        if (len(errors) != 2 or any(type(error) not in (int, float) or not math.isfinite(error) or error < 0 for error in errors)
                or max(errors) != check["max_abs_error"]):
            raise ValueError(f"per-output errors differ: {case['name']}")

    plan = sealed("plan.json")
    context = fingerprint(plan)
    if any(plan[key] != summary[key] for key in ("source_sha256", "inputs_sha256", "entry", "runtime", "limits")):
        raise ValueError("source search plan differs from summary")
    proposal_plan = plan.get("proposal")
    if proposal_plan != summary.get("proposal"):
        raise ValueError("source proposal plan differs from summary")
    catalog = sealed("selection.json", context)
    if fingerprint(catalog) != fingerprint(summary["selection"]):
        raise ValueError("source search catalog differs")
    profiles = sealed("profile.json", context)
    execution = {}
    revision = proposal_plan.get("revision_seed") if proposal_plan else None
    live_trace = (proposal_plan and proposal_plan.get("execution_feedback") and len(summary["attempts"]) > 1
                  and summary["attempts"][0]["outcome"] == "within_noise")
    if revision:
        first, _, archived_profiles, _ = revision_seed(bundle / "seed.zip", proposal_plan, plan)
        if profiles != archived_profiles:
            raise ValueError("revision baseline hotspots differ from the common seed")
    elif live_trace:
        first = summary["attempts"][0]
    if live_trace or (revision and revision["execution_feedback"]):
        observed = sealed("execution.json", context)
        visible = {row["name"]: row["input_sha256"] for row in profiles if row["name"] not in proposal_plan["holdouts"]}
        if set(observed["scenarios"]) != set(visible) or any(
                row["input_sha256"] != visible[label] or row["baseline"]["sha256"] != summary["source_sha256"]
                or row["candidate"]["sha256"] != first["candidate_sha256"] for label, row in observed["scenarios"].items()):
            raise ValueError("visible execution trace differs from the seed code or inputs")
        execution = execution_facts(observed)
    inputs = summary["inputs"]
    syntax = (bundle / "original.py").read_bytes().decode("utf-8")
    validated_inputs = validate_inputs(load_object(bundle / "input-spec.json"), syntax, summary["entry"])
    limits = summary["limits"]
    if inputs != validated_inputs or limits != search_limits(inputs, limits["max_candidates"], limits["pair_budget"]):
        raise ValueError("source search limits or input specification differ")
    cases = {profile["name"]: profile["input_sha256"] for profile in profiles}
    if set(cases) != {case["name"] for case in inputs["scenarios"]}:
        raise ValueError("profile input scenarios differ")
    for case, profile in zip(inputs["scenarios"], profiles, strict=True):
        if case["name"] != profile["name"]:
            raise ValueError("profile scenario order differs from input specification")
        if "capture" in case:
            check = profile.get("capture_check", {})
            error = check.get("max_abs_error")
            if (profile["input_sha256"] != captured_digests(case) or check.get("passed") is not True or
                    check.get("rtol") != inputs["rtol"] or check.get("atol") != inputs["atol"] or
                    type(error) not in (float, int) or not math.isfinite(error) or error < 0):
                raise ValueError(f"captured replay fingerprints or reference check differ: {case['name']}")
            verify_output_errors(case, check)
    rewrites = {item.id: item for item in find_rewrites(syntax, summary["entry"])}
    if fingerprint(catalog) != fingerprint(search_catalog(plan, rewrites.values(), profiles, syntax, inputs["scenarios"])):
        raise ValueError("source search candidates differ from source or measured hotspots")
    if proposal_plan:
        facts, _ = visible_evidence(profiles, inputs, proposal_plan["holdouts"], proposal_plan["frozen"])
    attempts = summary["attempts"]
    budget = limits["pair_budget"]
    checked, pair_names = [], set()
    remaining = [item["id"] for item in catalog["eligible"]]
    for number, (trial, choice) in enumerate(zip(attempts, summary["choices"], strict=True), 1):
        candidate = trial["candidate_id"]
        folder = f"trials/{number:02d}"
        turn = fingerprint([context, number, budget, checked])
        if (trial["folder"] != folder or candidate not in remaining or candidate != choice["candidate_id"] or
                (candidate != remaining[0] if proposal_plan else choice["legal"] != remaining) or
                number > limits["max_candidates"] or budget < limits["pairs_per_candidate"] or
                choice != sealed(f"{folder}/choice.json", turn) or
                trial != sealed(f"{folder}/attempt.json", fingerprint([turn, candidate]))):
            raise ValueError(f"invalid source trial order, code or budget: {folder}")
        if plan.get("graph_version") and not proposal_plan:
            item = next(row for row in catalog["eligible"] if row["id"] == candidate)
            if (choice.get("opportunities", []) != item["opportunities"] or
                    not set(choice["evidence"]) & set(item["evidence"])):
                raise ValueError("choice refers to unrelated graph evidence")
        if proposal_plan:
            if "final" in inputs and not proposal_plan["frozen"]:
                feedback = choice.get("revision_feedback", [])
                if (choice.get("input_scope") != ["visible"] or len(feedback) != number-1 or
                        any(set(row[field]) - {"visible"} for row in feedback for field in ("correctness", "performance"))):
                    raise ValueError("proposal input scope differs")
            frozen = proposal_plan["frozen"]
            output = frozen["proposal"] if frozen else choice["audit"].get("output")
            sealed_proposal, keep = proposal_decision(output)
            refs = (output or {}).get("execution_fact_ids", [])
            available = execution if number == 2 or revision else {}
            if (choice["proposal"] != sealed_proposal or choice.get("keep_original") != keep or
                    (output and bool(refs) != bool(available)) or any(ref not in available for ref in refs)):
                raise ValueError(f"proposal differs from the model or replay record: {folder}")
            if sealed_proposal is None:
                if trial != rejected_trial(candidate, folder, keep=keep) or any(f"{folder}/{name}" in names for name in ("candidate.py", "patch.diff")):
                    raise ValueError(f"rejected proposal has candidate artifacts: {folder}")
                checked.append(candidate)
                remaining.remove(candidate)
                continue
            code = apply_proposal(syntax, summary["entry"], sealed_proposal, facts, strategy=proposal_plan.get("strategy", "legacy"))
            filename = proposal_plan["filename"]
        else:
            code = rewrite_source(syntax, summary["entry"], rewrites[candidate])
            filename = trial.get("filename")
        if verify_candidate_files(bundle / folder, syntax, code, filename) != trial["candidate_sha256"]:
            raise ValueError(f"source trial candidate fingerprint differs: {folder}")
        measurements, checks = trial["measurements"], trial["correctness"]
        if set(checks) != set(cases) or set(measurements) != (set(cases) if all(row["passed"] for row in checks.values()) else set()):
            raise ValueError(f"source trial scenario coverage differs: {folder}")
        for case in inputs["scenarios"]:
            label = case["name"]
            digests = cases[label]
            check_id = fingerprint([context, candidate, trial["candidate_sha256"], label, digests])
            if checks[label] != sealed(f"{folder}/check-{label}.json", check_id):
                raise ValueError(f"source trial correctness differs: {folder}/{label}")
            verify_output_errors(case, checks[label])
            if label not in measurements:
                continue
            binding = {"candidate_id": candidate, "candidate_sha256": trial["candidate_sha256"], "input_sha256": digests,
                       "condition_sha256": context, "scenario": label}
            verify_measurements(bundle, measurements[label], binding, inputs, pair_names,
                                folder=f"{folder}/", quality="quality_version" in plan)
        if score(checks, measurements) != (trial["score"], trial["outcome"]):
            raise ValueError(f"source trial verdict differs: {folder}")
        checked.append(candidate)
        remaining.remove(candidate)
        if ends_search(trial, proposal_plan):
            remaining.clear()
        budget -= len(trial_pairs(trial))
    if remaining and len(attempts) < limits["max_candidates"] and budget >= limits["pairs_per_candidate"]:
        raise ValueError("source search stopped with an affordable candidate")
    expected_stop = stop_reason(catalog, remaining, attempts, limits)
    review = sealed("final-review.json", fingerprint([context, attempts, expected_stop]))
    ranked = podium(attempts)
    winner = ranked[0] if ranked and not review["withheld"] else None
    if ("final" in inputs) != ("input_digests" in plan) or ("intake" in summary) != ("intake_sha256" in plan):
        raise ValueError("input validation protocol differs")
    if "final" in inputs:
        from .source_intake import verify_intake

        winner = verify_intake(bundle, plan, summary, cases, context, winner)
    if (summary["stop"] != expected_stop or review != summary["review"] or summary["recommended"] != bool(winner) or
            summary["selected"] != (winner["candidate_id"] if winner else None) or summary["remaining_budget"] != budget or
            summary["completed_pairs"] != len(pair_names) or pair_names != {name for name in names if "/pairs/" in name} or
            summary["costs"] != search_costs(attempts, summary["choices"], review, summary.get("intake"))):
        raise ValueError("final source search decision or cost differs")
    if winner and any(sha256(bundle / name) != sha256(bundle / winner["folder"] / name) for name in ("candidate.py", "patch.diff")):
        raise ValueError("recommended files differ from winning candidate")
    if (summary["correctness"], summary["measurements"]) != ((winner["correctness"], winner["measurements"]) if winner else ({}, {})):
        raise ValueError("source search winning measurements differ from their trial")
    if not winner and {"candidate.py", "patch.diff"} & names:
        raise ValueError("source search has deployable files without a recommendation")
    return {"run_id": summary["run_id"], "pairs": len(pair_names), "verified_files": len(names), "attempts": len(attempts),
            "selected": summary["selected"], "recommended": summary["recommended"]}
