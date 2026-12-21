"""Budgeted source search and its portable evidence format."""

import hashlib
import math
from pathlib import Path
from statistics import median
from time import perf_counter

from . import source_backend as engine
from .decision import CallJournal, call_metrics
from .experiment import load_object, save_result, save_text
from .model_api import model_settings
from .pair import execution_lock, fingerprint
from .portfolio import sha256
from .source_feedback import adapt, observation, public_history
from .source_generation import apply_edits, ast_id, generation_catalog
from .source_graph import VERSION, analyze, ranking
from .source_graph_report import candidates, graph_lines, graph_report, timeline
from .source_rules import find_rewrites, rewrite_source
from .source_replay import captured_digests
from .source_runtime import load_entry, materialize_cases, validate_inputs, validation_case, witness_plan
from .source_task import (FASTER, all_faster, audit_call, cached, check_candidate, discover_candidates,
                          freeze_text, measure_pairs, pair_schedule, profile_baseline, public_audit, read_checkpoint, read_source_job, report_heading,
                          save_candidate, sysinfo, trial_pairs, verify_bound_pair, verify_candidate_files, verify_measurements)
from .source_proposals import (CONTEXT_LIMIT, CONTEXT_REJECTION, apply_proposal, context_record, proposal_decision, proposal_request,
                               propose, validate_edit, visible_evidence)
from .source_execution import execution_comparison, execution_facts, private_scenarios, revision_seed, validate_execution

SLOWER = "候选更慢"
METRIC = "max_min_scene_median_speedup"
CONTRACT = 3  # Exact integral outputs and ordered dictionaries.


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


def visible_score(trial, hidden):
    checks = {k: v for k, v in trial["correctness"].items() if k not in hidden}
    results = {k: v for k, v in trial["measurements"].items() if k not in hidden}
    value, outcome = score(checks, results)
    return dict(trial, correctness=checks, measurements=results, score=value, outcome=outcome)


def search_costs(attempts, choices, review, intake=None):
    pairs = [pair for trial in attempts for pair in trial_pairs(trial)]
    planner = [{**item["audit"], "action_changed": item["changed_order"]} for item in choices if item["audit"]]
    reviewer = [{**review["audit"], "conclusion_changed": bool(review["withheld"])}] if review["audit"] else []
    assistance = [intake["audit"]] if intake and intake["request"]["version"] >= 2 and intake["audit"] else []
    return {"candidate_attempts": len(attempts), "gpu_pairs": len(pairs), "gpu_wall_ms": sum(pair["gpu_wall_ms"] for pair in pairs),
            **({"input_assistance": call_metrics(assistance)} if assistance else {}),
            "models": call_metrics(assistance + planner + reviewer), "planner": call_metrics(planner), "reviewer": call_metrics(reviewer)}


def choose(remaining, previous, goal, budget, settings, journal, turn, backend, *, history=()):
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
    if history:
        payload["previous_results"] = public_history(history)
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


def podium(attempts):
    if attempts and attempts[-1]["outcome"].startswith("measurement_"):
        return []
    return sorted((row for row in attempts if row["score"] is not None), key=lambda row: (-row["score"], row["candidate_id"]))


def next_turn(catalog, attempts, limits, proposals, reserved=0):
    """Derive the legal options from committed work, including the last affordable proposal slot."""
    budget = limits["pair_budget"] - reserved - sum(len(trial_pairs(t)) for t in attempts)
    tried = {t["candidate_id"] for t in attempts}
    remaining = [r for r in catalog["eligible"] if r["id"] not in tried]
    if "compiler" in catalog:
        compiled = [t for t in attempts if "economics" in t]
        if len(compiled) >= catalog["compiler"]["limit"] or any(
                t["outcome"] == "passed" or t["correctness"]["visible"].get("kind") in ("compile", "graph_break", "unconfirmed")
                for t in compiled):
            remaining = [r for r in remaining if "implementation" not in r]
    last = attempts[-1]["outcome"] if attempts else ""
    pure_model = proposals and not catalog.get("mixed")
    if last.startswith("measurement_"):
        stop = last
    elif not catalog["eligible"]:
        stop = "no_eligible_candidate"
    elif pure_model and last == "keep_original" and catalog.get("generation"):
        stop = "keep_original"
    elif not remaining and catalog.get("generation") and all(t["outcome"] == "proposal_rejected" for t in attempts):
        stop = "all_proposals_rejected"
    elif not remaining or (pure_model and last == "passed"):
        stop = "all_candidates_attempted"
    elif len(attempts) >= limits["max_candidates"]:
        stop = "candidate_limit"
    elif budget < limits["pairs_per_candidate"]:
        stop = "pair_budget"
    else:
        if pure_model:
            return remaining[:1], True, budget, None
        if not proposals:
            return remaining, False, budget, None
        slots = {r["id"] for r in catalog["eligible"] if r["origin"] == "model_generation"}
        affordable = min(limits["max_candidates"] - len(attempts), budget // limits["pairs_per_candidate"])
        if affordable == 1 and slots.isdisjoint(tried):
            slot = next(row for row in remaining if row["id"] in slots)
            return [slot], True, budget, None
        if remaining[0]["id"] in slots:
            return remaining[:1], True, budget, None
        return [r for r in remaining if r["id"] not in slots], False, budget, None
    return [], False, budget, stop


def checked_choice(choice, options, model_turn, mode, number, proposal_plan):
    legal = [row["id"] for row in options]
    key = choice["candidate_id"]
    if (key not in legal or ("proposal" in choice) != model_turn or
            choice["changed_order"] is not (key != legal[0])):
        raise ValueError("candidate outside the scheduled choices")
    item = options[legal.index(key)]
    audit = choice["audit"]
    turn = 2 if proposal_plan and proposal_plan.get("revision_seed") else number
    if audit and (audit["turn"] != turn or audit["role"] != "planner"
                  or (audit["status"] == "validated") != bool(audit.get("output"))):
        raise ValueError("inconsistent model audit")
    if model_turn:
        if choice.get("opportunities", []) != item.get("opportunities", []):
            raise ValueError("model target differs from scheduled opportunity")
        frozen = proposal_plan and proposal_plan["frozen"]
        if frozen:
            if audit or choice["proposal"] != frozen["proposal"]:
                raise ValueError("proposal differs from frozen replay")
        elif choice["reason"] == "context_limit":
            if (audit or choice["context"]["bytes"] <= CONTEXT_LIMIT or choice["proposal"] is not None
                    or choice.get("keep_original") != CONTEXT_REJECTION):
                raise ValueError("invalid context limit")
        elif not audit or proposal_decision(audit.get("output")) != (choice["proposal"], choice.get("keep_original")):
            raise ValueError("proposal differs from the model record")
    else:
        if choice["legal"] != legal or bool(audit) != (mode != "rules" and len(legal) > 1):
            raise ValueError("candidate set or planner authorization differs")
        selected = audit.get("output") if audit else None
        if (key != (selected["candidate_id"] if selected else legal[0]) or
                selected and choice["evidence"] != selected["evidence"]):
            raise ValueError("candidate differs from the planner decision")
        if (choice.get("opportunities", []) != item.get("opportunities", []) or
                not set(choice["evidence"]) & set(item["evidence"])):
            raise ValueError("choice refers to unrelated graph evidence")
    return item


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


def search(directory, catalog, limits, settings, goal, context, journal, attempt, progress, *,
           backend=None, propose_candidate=None, proposal_plan=None, verify_restored=None,
           plan=None, source=None, trace=None, replay=False, model_evidence=None):
    """Run and replay the same schedule. Once frozen, only local screening can advance."""
    attempts, choices, history, items = [], [], [], []
    policy = (plan or {}).get("search")
    adaptive = policy == "feedback"
    proposals = bool(proposal_plan or propose_candidate)
    freeze_path = directory / "freeze.json"
    frozen = freeze_path.exists()
    if policy and not frozen and (replay or (directory / "check-final.json").exists() or any(directory.glob("trials/*/screen.json"))
                                  or any(directory.glob("trials/*/check-selection.json"))):
        raise ValueError("missing frozen visible decisions before screening")

    def stage(path, identity, produce, *, closed=False):
        if replay or closed:
            if not path.is_file():
                raise ValueError(f"missing committed stage: {path.name}")
            record, reused = read_checkpoint(path, identity), True
        else:
            record, reused = cached(path, identity, produce)
        if reused and not replay and record.get("audit") and not any(
                public_audit(r) == record["audit"] for r in journal.records()):
            raise ValueError("stored decision differs from call journal")
        return record, reused

    traced = False
    reserved = 0
    while True:
        options, model_turn, budget, stop = next_turn(catalog, attempts, limits, proposals, reserved)
        if stop:
            break
        number = len(attempts) + 1
        folder = directory / "trials" / f"{number:02d}"
        closed = frozen or (directory / "trials" / f"{number+1:02d}").exists()
        identity = [context, number, budget, [row["candidate_id"] for row in attempts]]
        started = perf_counter()
        if policy:
            first = options[0]["id"]
            reason = "static_order"
            if adaptive and history:
                options, reason = adapt(source, catalog, options, history, model_turn, legacy=plan["contract"] == 4)
            leaders = podium(attempts)
            decision = dict(action=reason, static_first=first, available=budget, reserved=reserved,
                            best=leaders[0]["candidate_id"] if leaders else None,
                            previous=history[-1]["id"] if history else None,
                            parent=options[0].get("parent", history[-1]["candidate_id"]) if history else None,
                            options=[r["id"] for r in options])
            identity.append(decision)
        turn_identity = fingerprint(identity)
        if folder.exists() and any(folder.iterdir()) and not (folder / "choice.json").exists():
            raise ValueError("missing choice for stored attempt")
        progress("selecting", None, attempts)

        def select():
            if model_turn:
                extra = {"history": history} if policy else {}
                action = propose_candidate(options[0]["id"], attempts, choices, number, **extra)
            else:
                action = choose(options, attempts, goal, budget, settings, journal, number, backend,
                                history=history if adaptive else ())
            if policy:
                action["decision"] = decision
            return action

        decision_ms = (perf_counter() - started) * 1000
        action, _ = stage(folder / "choice.json", turn_identity, select, closed=closed)
        if policy and action["decision"] != decision:
            raise ValueError("decision differs from preceding visible evidence or budget")
        candidate = checked_choice(action, options, model_turn, settings["mode"], number, proposal_plan)
        progress("checking", candidate["id"], attempts)
        if model_turn:
            candidate = candidate | {"proposal": action["proposal"], "keep": action.get("keep_original")}
            if policy:
                validate_request(plan, catalog, source, action, choices, history, *model_evidence)
        key = fingerprint([turn_identity, candidate["id"]])
        trial, restored = stage(
            folder / "attempt.json", key,
            lambda: attempt(folder, candidate, lambda step: progress(step, candidate["id"], attempts)),
            closed=closed or (folder / "feedback.json").exists())
        if trial["candidate_id"] != candidate["id"]:
            raise ValueError("attempt differs from scheduled candidate")
        if restored and verify_restored:
            verify_restored(folder, candidate, trial)
        attempts.append(trial)
        choices.append(action)
        items.append(candidate)
        if policy:
            if trial["outcome"] == "passed":
                reserved += limits["pairs_per_candidate"] // 2
            observed = None
            code = (folder / "candidate.py").read_bytes().decode() if trial["candidate_sha256"] else None
            if (plan["trace_feedback"] and "implementation" not in candidate and not traced and trial["outcome"] == "within_noise"
                    and not next_turn(catalog, attempts, limits, proposals, reserved)[3]):
                observed, _ = stage(folder / "trace.json", fingerprint([key, trial["candidate_sha256"]]),
                                    lambda: trace(folder), closed=closed or (folder / "feedback.json").exists())
                validate_execution(observed, plan["entry"], {"visible": plan["input_digests"]["visible"]},
                                   source, code, legacy=plan["contract"] == 4)
                traced = True
            elif (folder / "trace.json").exists():
                raise ValueError("unexpected execution trace")
            started = perf_counter()
            fact = observation(candidate, action, trial, code, observed)
            identity = (fact.get("backend"), fact["ast_sha256"])
            if fact["ast_sha256"] and identity in {(r.get("backend"), r["ast_sha256"]) for r in history}:
                raise ValueError("duplicate candidate AST")
            record, _ = stage(folder / "feedback.json", fingerprint([key, trial, action]),
                              lambda: dict(fact=fact, processing_ms=decision_ms + (perf_counter()-started)*1000,
                                           trace_ms=observed["trace_wall_ms"] if observed else 0), closed=closed)
            if (fingerprint(fact) != fingerprint(record["fact"]) or record["trace_ms"] != (observed["trace_wall_ms"] if observed else 0)
                    or not all(0 <= record[k] < math.inf for k in ("processing_ms", "trace_ms"))):
                raise ValueError("feedback differs from measured visible facts")
            history.append(record["fact"])
    if policy and {p.name for p in (directory / "trials").glob("*") if p.is_dir()} != {
            f"{i+1:02d}" for i in range(len(attempts))}:
        raise ValueError("unexpected trial outside visible search")
    progress("reviewing", None, attempts)
    ranked = podium(attempts)

    def review_visible():
        hidden = settings.get("holdouts")
        if policy or not hidden or not ranked:
            return review_podium(ranked, goal, settings["mode"], settings, journal, backend)
        # Recompute the trigger and ordering without holdout outcomes, including
        # candidates that only failed on a private measurement.
        public = podium([visible_score(t, hidden) for t in attempts])
        if not public or public[0]["candidate_id"] != ranked[0]["candidate_id"]:
            return {"reason": "private_selection", "audit": None, "withheld": None}
        return review_podium(public, goal, settings["mode"], settings, journal, backend)

    review, _ = stage(directory / "final-review.json", fingerprint([context, attempts, stop]),
                      review_visible, closed=frozen)
    if catalog.get("generation"):
        audit = review["audit"]
        if audit and settings["mode"] not in ("adaptive", "planner+reviewer"):
            raise ValueError("unauthorized review")
        reject = audit and audit.get("output", {}).get("verdict") == "reject"
        if review["withheld"] != (ranked[0]["candidate_id"] if reject and ranked else None):
            raise ValueError("review differs from ranked winner")
    extra = {}
    if policy:
        shortlist = [t["candidate_id"] for t in ranked] if not review["withheld"] else []
        freeze = dict(search=policy, stop=stop, reserved=reserved, available=budget,
                      shortlist=shortlist, facts=[r["id"] for r in history],
                      decisions=fingerprint(choices), review=fingerprint(review))
        seal = fingerprint([context, freeze])
        locked, _ = stage(freeze_path, seal, lambda: freeze)
        if locked != freeze:
            raise ValueError("visible search freeze differs from decisions")
        unspent = reserved
        unstable = None
        for i, (trial, item) in enumerate(zip(attempts, items)):
            folder = directory / trial["folder"]
            path = folder / "screen.json"
            if trial["candidate_id"] not in shortlist or unstable:
                if path.exists() or (folder / "check-selection.json").exists():
                    raise ValueError("unscheduled selection evidence")
                continue
            progress("screening", item["id"], attempts)
            screen, restored = stage(path, fingerprint([seal, item["id"]]),
                                     lambda: attempt(folder, item, lambda step: progress(step, item["id"], attempts), screen=True),
                                     closed=(directory / "check-final.json").exists())
            if restored:
                verify_restored(folder, item, screen, screen=True)
            checks = trial["correctness"] | screen["correctness"]
            measurements = trial["measurements"] | screen["measurements"]
            attempts[i] = dict(trial, correctness=checks, measurements=measurements,
                               **engine.evaluate(checks, measurements, plan, score, screen.get("restart_failure")))
            if "discarded_pairs" in screen:
                attempts[i]["discarded_pairs"] = screen["discarded_pairs"]
            outcome = attempts[i]["outcome"]
            unspent -= len(trial_pairs(screen))
            if outcome.startswith("measurement_"):
                unstable = outcome
        budget += unspent
        ranked = [] if unstable or not shortlist else podium(attempts)
        if unstable:
            stop = unstable
        extra.update(freeze=freeze, released=unspent, feedback=history)
    winner = ranked[0] if ranked and not review["withheld"] else None
    return {"attempts": attempts, "choices": choices, "review": review, "stop": stop, "remaining_budget": budget,
            "selected": winner["candidate_id"] if winner else None, **extra}


def proposal_catalog(rule_catalog, plan, limit):
    if not plan:
        return rule_catalog
    frozen = plan["frozen"]
    ids = [frozen["candidate_id"]] if frozen else ["proposal-2"] if plan.get("revision_seed") else [f"proposal-{index}" for index in range(1, limit + 1)]
    return {**rule_catalog, "eligible": [{"id": candidate_id, "strategy": "model"} for candidate_id in ids],
            "reason": "model proposals from visible profiling evidence"}


def search_catalog(plan, rewrites, profiles, source, scenarios):
    proposal = plan.get("proposal")
    version = plan.get("graph_version")
    if "graph_version" in plan and (type(version) is not int or version not in (1, VERSION)):
        raise ValueError("unknown graph evidence version")
    holdouts = private_scenarios(plan)
    visible = [p for p in profiles if not version or p["name"] not in holdouts]
    try:
        # A private scenario can veto a patch locally, but must not decide
        # which source regions or guards an authorized planner sees.
        scope = scenarios
        if "generation" in plan and (plan.get("search") or proposal or plan["mode"] != "rules"):
            scope = [case for case in scenarios if case["name"] not in holdouts]
        catalog = discover_candidates(rewrites.values(), visible, source, plan["entry"], scope)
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
    if "generation" in plan:
        catalog = generation_catalog(catalog, plan, ranked, visible, source, rewrites)
        return engine.expand(catalog, plan, visible) if "probe" in plan else catalog
    order = {item["id"]: i for i, item in enumerate(ranked)}
    eligible.sort(key=lambda c: order[c["opportunities"][0]] if c["opportunities"] else len(order))
    if eligible and eligible[0]["opportunities"]:
        catalog.update(selected=eligible[0]["id"], reason="highest ranked linked opportunity")
    elif ranked and not eligible:
        catalog["reason"] = "structural opportunities found without an eligible measured rewrite"
    return proposal_catalog(catalog, proposal, plan["limits"]["max_candidates"])


def pair_binding(context, candidate, code_hash, label, digests, check, settings):
    binding = dict(candidate_id=candidate, candidate_sha256=code_hash, input_sha256=digests,
                   condition_sha256=context, scenario=label)
    if "execution" in check:
        binding.update(execution_id=fingerprint(check),
                       calls_per_arm=engine.calls_per_arm(settings))
    return binding


def implementation(source, entry, item, rewrites):
    key = item.get("implementation", item["id"])
    if key == "original":
        return source
    return apply_edits(source, item["edits"]) if "edits" in item else rewrite_source(source, entry, rewrites[key])


def verify_catalog(stored, expected):
    # Only wall time belongs to the original run. All other fields are deterministic.
    if "generation" in expected:
        elapsed = stored["analysis_ms"]
        if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("invalid generation time")
        expected["analysis_ms"] = elapsed
    if fingerprint(expected) != fingerprint(stored):
        raise ValueError("source search candidates differ from source or measured hotspots")


def rejected_trial(candidate_id, folder, *, keep=False):
    return {"candidate_id": candidate_id, "candidate_sha256": None, "folder": folder,
            "correctness": {}, "measurements": {}, "score": None, "outcome": "keep_original" if keep else "proposal_rejected"}


def model_guidance(plan, catalog, slot, choices, history=()):
    row = next(item for item in catalog["eligible"] if item["id"] == slot)
    return {"region": next((catalog["targets"][key] for key in row["opportunities"]), None),
            "backend": plan["runtime"], "source_sha256": plan["source_sha256"],
            "remaining_candidates": plan["limits"]["max_candidates"] - len(choices),
            "attempted": [c["candidate_id"] for c in choices],
            **({"visible_feedback": public_history(history)} if history and plan.get("search") == "feedback" else {})}


def validate_request(plan, catalog, source, action, choices, history, facts, layouts):
    proposal = plan["proposal"]
    guidance = model_guidance(plan, catalog, action["candidate_id"], choices, history)
    _, payload = proposal_request(source, plan["entry"], plan["goal"], facts, layouts, [],
                                  proposal["strategy"], guidance)
    if action["context"] != context_record(payload) or action.get("revision_feedback") or action["input_scope"] != ["visible"]:
        raise ValueError("feedback model request differs from visible history")
    if action["proposal"]:
        code = apply_proposal(source, plan["entry"], action["proposal"], facts, strategy=proposal["strategy"])
        validate_edit(source, code, action["proposal"], guidance["region"])
        if ast_id(code) in {ast_id(source), *(r.get("ast_sha256") for r in catalog["eligible"] + list(history))}:
            raise ValueError("duplicate candidate AST")


def profile_identity(plan):
    # Compiler capability is decided from the completed visible profile.
    if plan["contract"] >= 7:
        plan = {k: v for k, v in plan.items() if k not in ("environment", "probe")}
    return fingerprint(plan)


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
        published = ("candidate.py", "patch.diff", "deployment.json")
        incomplete = not (directory / "summary.json").exists()
        interrupted = incomplete and any((directory / name).exists() for name in published)
        if interrupted:
            # These root files are derived. Never touch the originals in trials/.
            for name in published:
                (directory / name).unlink(missing_ok=True)
        runtime = sysinfo()
        plan_path = directory / "plan.json"
        stored_plan = read_checkpoint(plan_path) if plan_path.exists() else None
        legacy = stored_plan is not None and stored_plan["contract"] == 2
        conditions = {"source_sha256": job["source_sha256"], "inputs_sha256": job["inputs_sha256"], "runtime": runtime,
                      "entry": job["entry"], "mode": job["mode"], "goal": job["goal"], "limits": limits, "contract": 2 if legacy else CONTRACT}
        staged = job.get("search")
        if not stored_plan or "run_id" in stored_plan:
            conditions["run_id"] = job["run_id"]
        if staged:
            conditions.update(contract=stored_plan["contract"] if stored_plan else 5, search=staged, trace_feedback=job["trace_feedback"])
        if job.get("graph_version") and not (proposal_plan or {}).get("revision_seed"):
            conditions["graph_version"] = job["graph_version"]
            if "generation" in job:
                conditions["generation"] = job["generation"]
        if job.get("holdouts"):
            conditions["holdouts"] = job["holdouts"]
        if job.get("quality_version"):
            conditions["quality_version"] = job["quality_version"]
        if proposal_plan:
            conditions["proposal"] = proposal_plan
        independent = "final" in inputs_settings
        if independent:
            from .source_intake import commitments, final_validation, verified_final

            if "intake_sha256" in job:
                intake = load_object(directory / "intake.json")["result"]
                conditions["intake_sha256"] = job["intake_sha256"]
                conditions["input_digests"] = intake["digests"]
            else:
                conditions["input_digests"] = commitments(inputs_settings)
        if "compiler" in job:
            if not (staged and independent):
                raise ValueError("compiled search requires independent staged inputs")
            if job["compiler"]["version"] not in (3, 4):
                raise ValueError("legacy compile checks are replay-only; submit a new run")
            conditions.update(contract=job["compiler"]["version"] + 5, compiler=job["compiler"],
                              alternates=witness_plan(inputs_settings, conditions["input_digests"]))
        context = fingerprint(conditions)
        if stored_plan is not None:
            if profile_identity(stored_plan) != context:
                raise ValueError("stored plan differs from current search conditions")
        elif "compiler" not in conditions:
            cached(plan_path, context, lambda: conditions)
        path = directory / "selection.json"
        if not path.exists() and (directory / "trials").exists():
            raise ValueError("missing candidate catalog for stored trials")
        if path.exists() and not (directory / "profile.json").exists():
            raise ValueError("missing profile for stored candidate catalog")
        seed = revision_seed(directory / "seed.zip", proposal_plan, conditions) if proposal_plan and proposal_plan.get("revision_seed") else None
        present = {path.relative_to(directory).as_posix() for path in directory.glob("trials/*/pairs/*.json")}
        committed = set(present)

        def progress(stage, current=None, attempts=()):
            save_result(directory / "progress.json", {"stage": stage, "current_candidate": current, "attempted_candidates": len(attempts),
                        "validated_candidates": [trial["candidate_id"] for trial in podium(attempts)],
                        "completed_pairs": len(committed), "remaining_budget": limits["pair_budget"] - len(committed),
                        "total_pairs": limits["pair_budget"], "reused_pairs": len(present)})

        if not (directory / "profile.json").exists():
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
            # Load endpoint settings for authorized generation only; ranking keeps its own mode.
            model_mode = "planner"
        model = model_settings(model_mode, timeout=75, max_tokens=1200 if proposal_plan else 512,
                               planner_calls=limits["max_candidates"] if model_mode != "rules" else 0,
                               reviewer_calls=int(model_mode in ("adaptive", "planner+reviewer")))
        if proposal_plan and not proposal_plan["frozen"]:
            model["mode"] = job["mode"]
        if independent:
            model["visible_only"] = True
        model["holdouts"] = private_scenarios(conditions)

        def materialize(screen=False, references=False):
            if staged:
                scope = {"scenarios": [inputs_settings["scenarios"][int(screen)]]}
                cases, refs = materialize_cases(scope, scope, include_references=False)
            else:
                cases, refs = materialize_cases(inputs_settings, raw_inputs, include_references=references)
            if independent and any(h != conditions["input_digests"][case["name"]] for case, _, h in cases):
                raise ValueError("materialized inputs differ from frozen probes")
            return cases, refs

        cases, references = materialize(references=True)
        baseline, profiles = profile_baseline(directory, job, source, inputs_text, context, cases, inputs_settings,
                                              references=references, seed=seed[2] if seed else None)
        del cases, references
        rewrites = {item.id: item for item in find_rewrites(source, job["entry"])}
        start = perf_counter()
        catalog = search_catalog(conditions, rewrites, profiles, source, inputs_settings["scenarios"])
        if "generation" in conditions:
            catalog["analysis_ms"] = (perf_counter() - start) * 1000
        if "compiler" in conditions:
            probe_path = directory / "probe.json"
            if stored_plan and not probe_path.exists():
                raise ValueError("missing backend probe")
            skip = engine.exclusion(conditions, catalog, profiles)
            conditions["environment"] = {} if skip else engine.environment()
            conditions["probe"], _ = cached(
                probe_path, fingerprint(conditions),
                lambda: dict(passed=False, kind=skip, reason=skip) if skip else engine.probe(conditions["environment"]))
            engine.check_policy(conditions, catalog, profiles)
            context = fingerprint(conditions)
            cached(plan_path, context, lambda: conditions)
            catalog = engine.expand(catalog, conditions, profiles)
        stored, reused = cached(path, context, lambda: catalog)
        if reused:
            verify_catalog(stored, catalog)
        propose_candidate = None
        if proposal_plan:
            hints = [] if "generation" in conditions else sorted(
                (item for scene in catalog.get("analysis", {}).values() for item in scene["opportunities"]), key=ranking)[:3]
            facts, layouts = visible_evidence(profiles, inputs_settings, proposal_plan["holdouts"], proposal_plan["frozen"])

            def propose_candidate(slot, previous, choices, turn, history=()):
                guidance = None
                if "generation" in conditions:
                    guidance = model_guidance(conditions, catalog, slot, choices, history)
                    guidance["known"] = [c["ast_sha256"] for c in catalog["eligible"] if "ast_sha256" in c]
                    if history:
                        guidance["known"].extend(f["ast_sha256"] for f in history)
                    else:
                        guidance["known"].extend(ast_id((directory / t["folder"] / "candidate.py").read_text(encoding="utf-8"))
                                                 for t, c in zip(previous, choices) if c.get("proposal"))
                    if staged or catalog["mixed"]:
                        previous, choices = [], []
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
                if enabled and previous and (visible_score(previous[-1], model["holdouts"]) if guidance else previous[-1])["outcome"] == "within_noise":
                    execution, _ = cached(directory / "execution.json", context, lambda: execution_comparison(
                        {"baseline": directory / "original.py", "candidate": saved}, job["entry"], inputs_settings,
                        raw_inputs, proposal_plan["holdouts"]))
                    visible = {p["name"]: p["input_sha256"] for p in profiles if p["name"] not in proposal_plan["holdouts"]}
                    validate_execution(execution, job["entry"], visible, source, saved.read_bytes().decode(),
                                       legacy="run_id" not in conditions)
                return propose(source, job["entry"], job["goal"], previous, choices, slot, proposal_plan, facts, layouts,
                               journal, model, turn, backend, execution=execution, opportunities=hints, guidance=guidance)

        def candidate_code(item):
            if "proposal" in item:
                return apply_proposal(source, job["entry"], item["proposal"], facts, strategy=proposal_strategy)
            return implementation(source, job["entry"], item, rewrites)

        def recheck_legacy(candidate, inputs):
            if not check_candidate(baseline, candidate, inputs, inputs_settings)["passed"]:
                raise ValueError("legacy candidate failed current correctness contract; start a new run")

        def verify_restored(folder, item, trial, screen=False):
            relative = folder.relative_to(directory).as_posix()
            if trial["folder"] != relative or trial["candidate_id"] != item["id"]:
                raise ValueError("stored attempt differs from scheduled candidate")
            if "proposal" in item and item["proposal"] is None:
                if trial != rejected_trial(item["id"], relative, keep=item["keep"]):
                    raise ValueError("stored rejection differs from proposal")
                return
            files = set()
            code = candidate_code(item)
            cases = {p["name"]: p["input_sha256"] for p in profiles}
            if screen:
                cases = {"selection": conditions["input_digests"]["selection"]}
            verify_trial(directory, trial, item, source, code, job["filename"], conditions, context, inputs_settings, cases, files)
            prefix = relative + "/pairs/" + (next(iter(cases)) + "-" if staged else "")
            if files != {name for name in present if name.startswith(prefix)}:
                raise ValueError("stored attempt differs from committed pairs")
            if legacy and trial["measurements"]:
                candidate = load_entry(code, folder / "candidate.py", job["entry"])
                cases, _ = materialize_cases(inputs_settings, raw_inputs, include_references=False)
                for _, inputs, _ in cases:
                    recheck_legacy(candidate, inputs)

        def attempt(folder, item, update, screen=False):
            if "proposal" in item and item["proposal"] is None:
                return rejected_trial(item["id"], folder.relative_to(directory).as_posix(), keep=item["keep"])
            code = candidate_code(item)
            if "source_sha256" in item and hashlib.sha256(code.encode()).hexdigest() != item["source_sha256"]:
                raise ValueError("candidate differs from generated code")
            candidate, code_hash = save_candidate(folder, job, source, code)
            cases, _ = materialize(screen)
            checks, measurements = {}, {}
            # Compiler searches are staged: exactly one specialization per attempt.
            compiled = "implementation" in item
            obj = failure = None
            discarded = []

            def build():
                nonlocal obj
                if not compiled:
                    return check_candidate(baseline, candidate, inputs, inputs_settings)
                check, obj = engine.prepare(baseline, candidate, inputs, dict(inputs_settings, case=validation), check_id)
                return check

            for case, inputs, digests in cases:
                validation = validation_case(conditions, case)
                check_id = fingerprint([context, item["id"], code_hash, case["name"], digests])
                path = folder / f"check-{case['name']}.json"
                if compiled and not path.exists() and (any((folder / "pairs").glob(f"{case['name']}-*.json"))
                                                       or any(folder.glob(f"restart-{case['name']}-*.json"))):
                    raise ValueError("missing preparation for committed compiler evidence")
                check, reused = cached(path, check_id, build)
                if compiled != ("execution" in check):
                    raise ValueError("check differs from scheduled backend")
                if compiled:
                    engine.validate_preparation(check, check_id, case=validation)
                if reused:
                    verify_check(case, check, inputs_settings)
                    if legacy and check["passed"]:
                        recheck_legacy(candidate, inputs)
                checks[case["name"]] = check
            if all(check["passed"] for check in checks.values()):
                update("benchmarking")
                for case, inputs, digests in cases:
                    binding = pair_binding(context, item["id"], code_hash, case["name"], digests,
                                           checks[case["name"]], inputs_settings)

                    if compiled and obj is None:
                        failure = engine.restart_failure(engine.restart_records(folder, validation, check_id))
                        schedule = list(pair_schedule(case["name"], inputs_settings["rounds"]))
                        if not failure and any("candidate" in roles and not (folder / "pairs" / f"{key}.json").exists()
                                               for key, _, roles in schedule):
                            restart = build()
                            record = engine.record_restart(folder, validation, restart, check_id)
                            failure = engine.restart_failure([record])
                            if not restart["passed"] and not failure:
                                raise RuntimeError("runtime environment unavailable: " + restart["reason"])
                        if failure:
                            # Retain the charged prefix as evidence, never compute performance on it.
                            for key, _, _ in schedule:
                                path = folder / "pairs" / f"{key}.json"
                                if not path.exists():
                                    break
                                discarded.append(dict(load_object(path)["result"], evidence=path.relative_to(directory).as_posix()))
                            break

                    def on_pair(pair_id, reused):
                        committed.add((folder / "pairs" / f"{pair_id.split('/', 1)[1]}.json").relative_to(directory).as_posix())
                        update("benchmarking")

                    measurements[case["name"]] = measure_pairs(folder, case["name"], {"baseline": baseline, "candidate": candidate},
                                                               inputs, inputs_settings, fingerprint(binding), on_pair,
                                                               measure=measure, binding=binding, quality="quality_version" in conditions,
                                                               compiled=obj)
                    for pair in measurements[case["name"]]["pairs"]:
                        pair["evidence"] = (folder / pair["evidence"]).relative_to(directory).as_posix()
            return {"candidate_id": item["id"], "candidate_sha256": code_hash, "filename": job["filename"],
                    "folder": folder.relative_to(directory).as_posix(),
                    "correctness": checks, "measurements": measurements, **engine.evaluate(checks, measurements, conditions, score, failure),
                    **({"discarded_pairs": discarded} if failure else {})}

        result = search(directory, catalog, limits, model, job["goal"], context, journal, attempt, progress,
                        backend=backend, propose_candidate=propose_candidate, proposal_plan=proposal_plan,
                        verify_restored=verify_restored, plan=conditions, source=source,
                        model_evidence=(facts, layouts) if proposal_plan else None,
                        trace=lambda folder: execution_comparison(
                            {"baseline": directory / "original.py", "candidate": folder / "candidate.py"},
                            job["entry"], inputs_settings, raw_inputs, ["selection"]))
        attempts = result["attempts"]
        pairs = [pair for item in attempts for pair in trial_pairs(item)]
        if {pair["evidence"] for pair in pairs} != committed:
            raise ValueError("committed pairs differ from the completed candidate attempts")
        winner = next((item for item in attempts if item["candidate_id"] == result["selected"]), None)
        if independent:
            progress("final_validation", result["selected"], attempts)
            if "intake_sha256" in conditions:
                result["intake"] = intake
            if (directory / "process.json").exists() and not (directory / "check-final.json").is_file():
                raise ValueError("missing independent check before deployment")
            result["final_validation"] = final_validation(directory, context, winner, baseline, job["entry"],
                                                          inputs_settings, conditions, recheck=legacy)
            winner = verified_final(directory, conditions, inputs_settings, context, winner, result["final_validation"])
        process = None
        if winner and "economics" in winner:
            progress("deployment", result["selected"], attempts)
            process_id = fingerprint([context, winner["candidate_sha256"], result["final_validation"]])
            candidate_path = directory / winner["folder"] / "candidate.py"
            process_path = directory / "process.json"
            if not process_path.exists() and (interrupted or not incomplete):
                raise ValueError("missing deployment evidence for published result")
            process, _ = cached(process_path, process_id,
                                lambda: engine.launch(directory, job["entry"], inputs_settings, candidate=candidate_path, plan=conditions))
        winner, decision = engine.deployment_decision(conditions, winner, process)
        result.update(decision, selected=winner["candidate_id"] if winner else None)
        names = {path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file()}
        if not incomplete:
            verify_search(directory, load_object(directory / "summary.json"), names)
            return
        summary = {**result, "search_version": 2, "contract": conditions["contract"],
                   "run_id": job["run_id"], "entry": job["entry"], "source_sha256": job["source_sha256"],
                   "inputs_sha256": job["inputs_sha256"], "inputs": inputs_settings, "runtime": runtime, "limits": limits,
                   "selection": catalog, "correctness": winner["correctness"] if winner else {},
                   "measurements": winner["measurements"] if winner else {}, "recommended": winner is not None,
                   "completed_pairs": len(pairs), "reused_pairs": len(present),
                   "elapsed_current_process_ms": (perf_counter() - started) * 1000,
                   "costs": search_costs(attempts, result["choices"], result["review"], result.get("intake"))}
        if proposal_plan:
            summary["proposal"] = proposal_plan
        verify_search(directory, summary, names, publishing=True)
        # Each file is atomic. summary.json is the commit marker for the set.
        try:
            save_text(directory / "report.md", search_report(directory, summary))
            if winner:
                for name in ("candidate.py", "patch.diff"):
                    freeze_text(directory / name, (directory / winner["folder"] / name).read_bytes().decode())
            if "deployment" in summary:
                save_result(directory / "deployment.json", summary["deployment"])
            save_result(directory / "summary.json", summary)
        finally:
            if not (directory / "summary.json").exists():
                for name in published:
                    (directory / name).unlink(missing_ok=True)


def decision_reason(summary):
    if failure := summary.get("deployment_failure"):
        return "Deployment veto: " + " / ".join(str(failure[k]) for k in
                                                ("failure", "kind", "scenario", "stage", "position", "exit_code") if failure.get(k))
    if "deployment" in summary:
        if fresh := summary["deployment"].get("fresh_process"):
            if fresh["scope"] == "same_cache_estimate":
                return "Inductor wins for initialized execution; estimated fresh gain only under matching cache and workload"
            return "Conditional Inductor gain after initialization and amortization only; fresh deployment not established"
        return ("Inductor wins on estimated total cost for the requested calls per specialization"
                if summary["deployment"]["expected_calls"] else "Inductor steady gain conditional on each scenario amortizing preparation")
    if summary["selected"] and "compiler" in summary:
        return f"{summary['selected']} won as an Eager rewrite under the requested cost policy"
    if summary["selected"]:
        return f"{summary['selected']} maximized the minimum measured scenario speedup"
    if summary.get("final_validation", {}).get("status") == "failed":
        return "independent final validation failed"
    if summary["review"]["withheld"]:
        return "review withheld the proposed patch"
    for trial in summary["attempts"]:
        if failure := trial.get("restart_failure"):
            return f"{trial['candidate_id']} rebuild veto: {failure['kind']} ({failure['evidence']})"
    stop = summary["stop"]
    if stop.startswith("measurement_"):
        return stop
    if not summary["selection"]["eligible"]:
        return summary["selection"]["reason"]
    if summary.get("contract", 2) >= 5:
        return f"{stop}: no attempted candidate passed all acceptance gates"
    return "no attempted candidate passed all acceptance gates"


def search_report(directory, summary):
    stop = f"停止原因 `{summary['stop']}`。剩余 {summary['remaining_budget']}"
    compiler = summary.get("compiler")
    rule = (" 对。按最差场景排序。指定调用次数时计入准备成本，未指定时仅给条件式建议。" if compiler else
            " 个配对。排序指标为各场景配对加速比中位数中的最小值，取该指标最高的通过候选。")
    lines = report_heading(summary) + ["## 候选搜索", "", stop + rule, "",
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
            verdict = "通过" if check["passed"] else "失败 · " + check["reason"].splitlines()[0].replace("|", "\\|")
            lines.append(f"| {number} | [{attempt['candidate_id']}]({attempt['folder']}/attempt.json) | {choice['reason']} | {name} | "
                         f"{verdict} | {error} | {latency} | {speedup} | {attempt['outcome']} |")
    if compiler:
        lines += ["", "### 后端与成本", summary["selection"]["reason"],
                  f"编译方案 {compiler['plans']}/{compiler['policy']['limit']}。准备与检查 {compiler['prepare_ms']:.3f} ms。"
                  "盈亏平衡仅针对同一输入特化，按包装与首次调用墙钟估算。"]
        for trial in summary["attempts"]:
            if failure := trial.get("restart_failure"):
                lines.append(f"- {trial['candidate_id']} 恢复否决 [{failure['kind']}]({trial['folder']}/{failure['evidence']})，"
                             f"{len(trial['discarded_pairs'])} 个部分配对只计成本。")
            for name, check in trial["correctness"].items():
                if exec_info := check.get("execution"):
                    cost = trial["economics"].get(name)
                    lines.append(f"- {trial['candidate_id']} / {name} · {exec_info['actual'] or '未确认'} · "
                                 f"首次调用 ms {exec_info.get('first_ms', '—')} · 平衡次数 {cost['break_even_calls'] if cost else '—'}")
                    if cost and "profitable_calls" in cost:
                        lines[-1] += f" · 已初始化进程严格获益从 {cost['profitable_calls']} 次开始"
        if summary["contract"] >= 7:
            lines.extend(engine.cost_notes(summary))
    if freeze := summary.get("freeze"):
        lines.extend(["", f"### 搜索历程 · {freeze['search']}", ""])
        for row in timeline(summary):
            lines.append("- [第 {turn} 轮](trials/{turn:02d}/feedback.json) · {candidate} · {action} · "
                         "轮前可用 {available_before} 对，预留 {reserved_before} 对 · Visible {visible} · {outcome}".format(**row))
        lines.append(f"[封存后筛选](freeze.json) · 预留 {freeze['reserved']} 对，释放 {summary['released']} 对。")
    if "generation" in summary["selection"]:
        lines.extend(["", "### 候选生成", ""])
        for row in candidates(summary):
            lines.append(f"- {row['id']} · {row['origin']} · {', '.join(row['opportunities'])} · "
                         f"{row.get('hypothesis', '见封存提案')} {row.get('risk', '')}")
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
            if "proposal" not in choice:
                continue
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
    if summary.get("deployment"):
        lines.append("[执行说明](deployment.json) · [配套源码](candidate.py)")
    elif summary["recommended"]:
        lines.append("[推荐候选代码](candidate.py) · [Unified diff](patch.diff)")
    return "\n".join(lines) + "\n"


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


def verify_trial(bundle, trial, item, syntax, code, filename, plan, context, inputs, cases, pair_names, restarts=None):
    folder, candidate = trial["folder"], trial["candidate_id"]
    if verify_candidate_files(bundle / folder, syntax, code, filename) != trial["candidate_sha256"]:
        raise ValueError(f"source trial candidate fingerprint differs: {folder}")
    measurements, checks = trial["measurements"], trial["correctness"]
    failure = trial.get("restart_failure")
    if set(checks) != set(cases) or set(measurements) != (set(cases) if not failure and all(row["passed"] for row in checks.values()) else set()):
        raise ValueError(f"source trial scenario coverage differs: {folder}")
    for case in inputs["scenarios"]:
        label = case["name"]
        if label not in cases:
            continue
        digests = cases[label]
        check_id = fingerprint([context, candidate, trial["candidate_sha256"], label, digests])
        if checks[label] != read_checkpoint(bundle / folder / f"check-{label}.json", check_id):
            raise ValueError(f"source trial correctness differs: {folder}/{label}")
        check = checks[label]
        verify_check(case, check, inputs)
        if ("execution" in check) != ("implementation" in item):
            raise ValueError("trial backend differs from scheduled execution")
        if "execution" in check:
            validation = validation_case(plan, case)
            legacy = plan["contract"] == 6
            engine.validate_preparation(check, check_id, case=validation, legacy=legacy)
            records = list(engine.restart_records(bundle / folder, validation, check_id, legacy=legacy))
            for _, restart in records:
                verify_check(case, restart, inputs)
            if restarts is not None:
                restarts.update(records)
            if engine.restart_failure(records) != failure:
                raise ValueError("trial contradicts sealed runtime rebuild")
        if not failure and label not in measurements:
            continue
        binding = pair_binding(context, candidate, trial["candidate_sha256"], label, digests, check, inputs)
        if failure:
            schedule = list(pair_schedule(label, inputs["rounds"]))
            prefix = trial["discarded_pairs"]
            if len(prefix) >= len(schedule):
                raise ValueError("failed restart requires an incomplete pair schedule")
            for pair, step in zip(prefix, schedule):
                name = f"{folder}/pairs/{step[0]}.json"
                verify_bound_pair(bundle, name, pair, step, binding, inputs["samples"])
                pair_names.add(name)
            continue
        verify_measurements(bundle, measurements[label], binding, inputs, pair_names,
                            folder=f"{folder}/", quality="quality_version" in plan)
    if ("discarded_pairs" in trial) != bool(failure) or failure and "implementation" not in item:
        raise ValueError("invalid discarded pair evidence")
    expected = engine.evaluate(checks, measurements, plan, score, failure)
    if ("economics" in trial) != ("economics" in expected) or any(trial[k] != v for k, v in expected.items()):
        raise ValueError(f"source trial verdict differs: {folder}")


def verify_search(bundle, summary, names, *, publishing=False):
    def sealed(name, identity=None):
        return read_checkpoint(bundle / name, identity)

    plan = sealed("plan.json")
    context = fingerprint(plan)
    if "run_id" in plan and plan["run_id"] != summary["run_id"]:
        raise ValueError("run_id differs from sealed plan")
    if type(plan["contract"]) is not int or plan["contract"] not in (2, CONTRACT, 4, 5, 6, 7, 8, 9) or plan["contract"] != summary.get("contract", 2):
        raise ValueError("search correctness contract differs")
    if any(plan[key] != summary[key] for key in ("source_sha256", "inputs_sha256", "entry", "runtime", "limits")):
        raise ValueError("source search plan differs from summary")
    if (("compiler" in plan) != (plan["contract"] >= 6) or ("probe.json" in names) != ("compiler" in plan)
            or "compiler" not in plan and any("/restart-" in name for name in names)):
        raise ValueError("missing compiler plan or probe")
    if "compiler" in plan:
        base = {k: v for k, v in plan.items() if k != "probe"}
        if sealed("probe.json", fingerprint(base)) != plan["probe"]:
            raise ValueError("probe differs from plan")
    staged = plan.get("search")
    if ((plan["contract"] >= 4) != bool(staged) or bool(staged) != ("freeze.json" in names)
            or bool(staged) != ("feedback" in summary) or staged and (
            staged not in ("staged", "feedback") or not plan.get("generation") or "final" not in summary["inputs"]
            or plan["trace_feedback"] and staged != "feedback" or not plan.get("quality_version"))):
        raise ValueError("invalid search protocol")
    proposal_plan = plan.get("proposal")
    if proposal_plan != summary.get("proposal"):
        raise ValueError("source proposal plan differs from summary")
    catalog = sealed("selection.json", context)
    if fingerprint(catalog) != fingerprint(summary["selection"]):
        raise ValueError("source search catalog differs")
    profiles = sealed("profile.json", profile_identity(plan))
    if "compiler" in plan:
        engine.check_policy(plan, catalog, profiles)
    execution = {}
    revision = proposal_plan.get("revision_seed") if proposal_plan else None
    live_trace = (proposal_plan and not catalog.get("mixed") and proposal_plan.get("execution_feedback") and len(summary["attempts"]) > 1
                  and (visible_score(summary["attempts"][0], private_scenarios(plan)) if "generation" in plan
                       else summary["attempts"][0])["outcome"] == "within_noise")
    syntax = (bundle / "original.py").read_bytes().decode("utf-8")
    if revision:
        first, _, archived_profiles, trace_code = revision_seed(bundle / "seed.zip", proposal_plan, plan)
        if profiles != archived_profiles:
            raise ValueError("revision baseline hotspots differ from the common seed")
    elif live_trace:
        first = summary["attempts"][0]
        trace_code = (bundle / first["folder"] / "candidate.py").read_bytes().decode()
    if live_trace or (revision and revision["execution_feedback"]):
        observed = sealed("execution.json", context)
        visible = {row["name"]: row["input_sha256"] for row in profiles if row["name"] not in proposal_plan["holdouts"]}
        validate_execution(observed, plan["entry"], visible, syntax, trace_code, legacy="run_id" not in plan)
        execution = execution_facts(observed)
    inputs = summary["inputs"]
    if ("alternates" in plan) != (plan["contract"] >= 8):
        raise ValueError("alternate input plan differs from contract")
    if "alternates" in plan:
        witness_plan(inputs, plan["input_digests"], sealed=plan["alternates"])
    validated_inputs = validate_inputs(load_object(bundle / "input-spec.json"), syntax, summary["entry"])
    limits = summary["limits"]
    if inputs != validated_inputs or limits != search_limits(inputs, limits["max_candidates"], limits["pair_budget"]):
        raise ValueError("source search limits or input specification differ")
    cases = {profile["name"]: profile["input_sha256"] for profile in profiles}
    profiled = inputs["scenarios"][:1] if staged else inputs["scenarios"]
    if set(cases) != {case["name"] for case in profiled}:
        raise ValueError("profile input scenarios differ")
    for case, profile in zip(profiled, profiles, strict=True):
        if case["name"] != profile["name"]:
            raise ValueError("profile scenario order differs from input specification")
        if "capture" in case:
            if profile["input_sha256"] != captured_digests(case) or profile["capture_check"]["passed"] is not True:
                raise ValueError(f"captured replay fingerprints or reference check differ: {case['name']}")
            verify_check(case, profile["capture_check"], inputs)
    rewrites = {item.id: item for item in find_rewrites(syntax, summary["entry"])}
    verify_catalog(catalog, search_catalog(plan, rewrites, profiles, syntax, inputs["scenarios"]))
    if proposal_plan:
        facts, layouts = visible_evidence(profiles, inputs, proposal_plan["holdouts"], proposal_plan["frozen"])
    attempts = summary["attempts"]
    pair_names = set()
    restarts = {}
    seen = {ast_id(syntax)} | {item["ast_sha256"] for item in catalog["eligible"] if "ast_sha256" in item}

    def verify_saved(path, item, trial, screen=False):
        folder = path.relative_to(bundle).as_posix()
        number = int(path.name)
        choice = summary["choices"][number - 1]
        candidate = item["id"]
        if trial["folder"] != folder or trial["candidate_id"] != candidate:
            raise ValueError("invalid source trial identity")
        if "proposal" in item:
            if not staged and "final" in inputs and not proposal_plan["frozen"]:
                feedback = choice.get("revision_feedback", [])
                if (choice.get("input_scope") != ["visible"] or len(feedback) != (0 if catalog.get("mixed") else number-1) or
                        any(set(row[field]) - {"visible"} for row in feedback for field in ("correctness", "performance"))):
                    raise ValueError("proposal input scope differs")
            if not staged and "generation" in plan:
                guidance = model_guidance(plan, catalog, candidate, summary["choices"][:number-1])
                _, payload = proposal_request(syntax, plan["entry"], plan["goal"], facts, layouts,
                                              choice.get("revision_feedback", []), proposal_plan["strategy"], guidance,
                                              execution=observed if live_trace and number == 2 else None,
                                              execution_refs=execution)
                if choice["context"] != context_record(payload):
                    raise ValueError("model target or visible context differs")
            output = choice["audit"].get("output") if choice["audit"] else None
            refs = (output or {}).get("execution_fact_ids", [])
            available = execution if number == 2 or revision else {}
            if output and (bool(refs) != bool(available) or any(ref not in available for ref in refs)):
                raise ValueError(f"proposal execution references differ: {folder}")
            sealed_proposal = choice["proposal"]
            if sealed_proposal is None:
                keep = choice.get("keep_original")
                if trial != rejected_trial(candidate, folder, keep=keep) or any(f"{folder}/{name}" in names for name in ("candidate.py", "patch.diff")):
                    raise ValueError(f"rejected proposal has candidate artifacts: {folder}")
                return
            code = apply_proposal(syntax, summary["entry"], sealed_proposal, facts, strategy=proposal_plan.get("strategy", "legacy"))
            if not staged and "generation" in plan:
                key = ast_id(code)
                if key in seen:
                    raise ValueError("duplicate candidate AST")
                seen.add(key)
                validate_edit(syntax, code, sealed_proposal, guidance["region"])
            filename = proposal_plan["filename"]
        else:
            code = implementation(syntax, summary["entry"], item, rewrites)
            filename = trial.get("filename")
        scope = {"selection": plan["input_digests"]["selection"]} if screen else cases
        verify_trial(bundle, trial, item, syntax, code, filename, plan, context, inputs, scope, pair_names, restarts)

    replayed = search(bundle, catalog, limits, {"mode": plan["mode"]}, plan["goal"], context, None,
                      None, lambda *_: None, proposal_plan=proposal_plan, verify_restored=verify_saved,
                      plan=plan, source=syntax, replay=True, model_evidence=(facts, layouts) if proposal_plan else None)
    if any(fingerprint(summary.get(key)) != fingerprint(value) for key, value in replayed.items() if key != "selected"):
        raise ValueError("search summary differs from replayed decisions, feedback or costs")
    if staged:
        cases["selection"] = plan["input_digests"]["selection"]
    review = replayed["review"]
    winner = next((t for t in attempts if t["candidate_id"] == replayed["selected"]), None)
    if ("final" in inputs) != ("input_digests" in plan) or ("intake" in summary) != ("intake_sha256" in plan):
        raise ValueError("input validation protocol differs")
    if "final" in inputs:
        from .source_intake import verify_intake

        winner = verify_intake(bundle, plan, summary, cases, context, winner)
    compiled = winner and "economics" in winner
    if ("process.json" in names) != bool(compiled and plan["contract"] >= 7):
        raise ValueError("deployment process check differs from selection")
    process = None
    if "process.json" in names:
        process = sealed("process.json", fingerprint([context, winner["candidate_sha256"], summary["final_validation"]]))
    winner, decision = engine.deployment_decision(plan, winner, process)
    if summary.get("deployment_failure") != decision.get("deployment_failure"):
        raise ValueError("deployment veto differs from process evidence")
    descriptor = decision.get("deployment")
    if (summary["recommended"] != bool(winner) or summary["selected"] != (winner["candidate_id"] if winner else None) or
            summary["completed_pairs"] != len(pair_names) or pair_names != {name for name in names if "/pairs/" in name} or
            summary["costs"] != search_costs(attempts, summary["choices"], review, summary.get("intake"))):
        raise ValueError("final source search decision or cost differs")
    if set(restarts) != set(bundle.glob("trials/*/restart-*.json")):
        raise ValueError("unexpected runtime rebuild")
    if "compiler" in plan:
        costs = engine.accounting(plan, summary, restarts.values())
        if publishing:
            summary["compiler"] = costs
        elif summary.get("compiler") != costs:
            raise ValueError("compiler costs differ from trial records")
    elif "compiler" in summary:
        raise ValueError("summary differs from compiler plan")
    if (summary.get("deployment") != descriptor or not publishing and (
            bool(descriptor) != ("deployment.json" in names)
            or descriptor and load_object(bundle / "deployment.json") != descriptor)):
        raise ValueError("deployment differs from selected execution plan")
    reason = decision_reason(summary)
    if publishing:
        summary["reason"] = reason
    elif summary["reason"] != reason:
        raise ValueError("final source decision reason differs from verified selection")
    if not publishing:
        report = (bundle / "report.md").read_text(encoding="utf-8")
        matches = (report == search_report(bundle, summary) if "run_id" in plan
                   else report.splitlines()[:3] == report_heading(summary)[:3])
        if not matches:
            raise ValueError("report differs from final source decision")
        if winner and any(sha256(bundle / name) != sha256(bundle / winner["folder"] / name) for name in ("candidate.py", "patch.diff")):
            raise ValueError("recommended files differ from winning candidate")
    if (summary["correctness"], summary["measurements"]) != ((winner["correctness"], winner["measurements"]) if winner else ({}, {})):
        raise ValueError("source search winning measurements differ from their trial")
    if not winner and {"candidate.py", "patch.diff"} & names:
        raise ValueError("source search has deployable files without a recommendation")
    return {"run_id": summary["run_id"], "pairs": len(pair_names), "verified_files": len(names), "attempts": len(attempts),
            "selected": summary["selected"], "recommended": summary["recommended"], "reason": summary["reason"]}
