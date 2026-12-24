from statistics import median
from time import perf_counter
from kernelagent.agent import hypotheses
from kernelagent.agent.decision import audit_call, call_metrics, public_audit
from kernelagent.agent.feedback import MEASURED_OUTCOMES, adapt, observation, public_history, revision_pairs, schedule_revision
from kernelagent.analysis.execution import validate_execution
from kernelagent.analysis.graph import valid_time
from kernelagent.benchmarking.pair import fingerprint
from kernelagent.optimization.catalog import validate_request
from kernelagent.optimization.fusion import revise
from kernelagent.optimization.proposals import CONTEXT_LIMIT, CONTEXT_REJECTION, proposal_decision
from kernelagent.runtime import inductor as engine
from kernelagent.runtime.contrast import compare
from kernelagent.runtime.trials import all_faster, cached, read_checkpoint, trial_pairs


SLOWER = "候选更慢"
METRIC = "max_min_scene_median_speedup"
CONTRACT = 3  # Exact integral outputs and ordered dictionaries.


def search_limits(settings, max_candidates, pair_budget, *, direct=False):
    pairs_per_candidate = 3 * settings["rounds"] * len(settings["scenarios"])
    if type(max_candidates) is not int or not 1 <= max_candidates <= 16:
        raise ValueError("candidate limit must be an integer between 1 and 16")
    budget = pair_budget
    if budget is None:
        budget = pairs_per_candidate * max_candidates
        if direct:
            budget += revision_pairs(pairs_per_candidate) - pairs_per_candidate
    if type(budget) is not int or not 0 <= budget <= 3072:
        raise ValueError("pair budget must be an integer between 0 and 3072")
    return {"max_candidates": max_candidates, "pair_budget": budget, "pairs_per_candidate": pairs_per_candidate,
            "metric": METRIC}


def search_budget(settings, max_candidates, pair_budget, compile_budget, kernel_search):
    revise = kernel_search in ("feedback", "fixed")
    if compile_budget is None:
        compile_budget = 2 if revise else 1
    can_revise = revise and max_candidates >= 2 and compile_budget >= 2
    limits = search_limits(settings, max_candidates, pair_budget, direct=can_revise)
    warning = None
    if revise:
        full = limits["pairs_per_candidate"]
        needed = full + revision_pairs(full)
        if not can_revise or limits["pair_budget"] < needed:
            warning = f"完整修订和直接对照需要至少 2 个候选、2 个编译方案和 {needed} 对。当前预算可能提前停止。"
    return limits, compile_budget, warning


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


def search_costs(attempts, choices, review, intake=None, decisions=()):
    pairs = [pair for trial in attempts for pair in trial_pairs(trial)]
    planner = [{**item["audit"], "action_changed": item["changed_order"]} for item in choices if item["audit"]]
    planner.extend(dict(d["audit"], action_changed=d["selected"] != d["default"]) for d in decisions)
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
        exhausted = len(compiled) >= catalog["compiler"]["limit"]
        independent = "backends" in catalog["compiler"]
        blocked = set()
        if independent:
            semantic = {"numeric", "layout", "alias", "structure", "mutation", "dtype", "shape",
                        "device", "offset", "stride", "rng", "scalar", "exact", "nonfinite"}
            invalid = {t["candidate_sha256"] for t in attempts
                       if t["correctness"].get("visible", {}).get("kind") in semantic or t.get("restart_failure")}
            remaining = [r for r in remaining if r.get("source_sha256") not in invalid]
        for trial in compiled:
            if exhausted or trial["outcome"] == "passed":
                exhausted = True
                break
            kind = trial["correctness"]["visible"].get("kind")
            if kind in (("no_cuda",) if independent else ("compile", "graph_break", "unconfirmed")):
                exhausted = True
                break
            if independent and kind in ("toolchain", "dll_load", "backend_missing", "no_compile_api", "triton_missing"):
                blocked.add(trial["candidate_id"].split("-", 1)[0])
        remaining = [r for r in remaining if "implementation" not in r
                     or not exhausted and r["id"].split("-", 1)[0] not in blocked]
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
           plan=None, source=None, trace=None, replay=False, model_evidence=None,
           settings_for_pairs=None, comparison_inputs=None, restarts=None, started_at=None, visible=None):
    """Run and replay the same schedule. Once frozen, only local screening can advance."""
    attempts, choices, history, items = [], [], [], []
    policy = (plan or {}).get("search")
    adaptive = policy == "feedback"
    proposals = bool(proposal_plan or propose_candidate)
    freeze_path = directory / "freeze.json"
    frozen = freeze_path.exists()
    final_done = (directory / "check-final.json").exists()
    winner_path = directory / "check-winner.json"
    screened = final_done or winner_path.exists()
    if policy and not frozen and (replay or screened or any(directory.glob("trials/*/screen.json"))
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
    tuning = (plan or {}).get("compiler", {}).get("kernel_search")
    agent = (plan or {}).get("agent")
    decisions = []
    skips = []
    guided = agent and plan["contract"] >= 15
    revision = direct = None
    while True:
        options, model_turn, budget, stop = next_turn(catalog, attempts, limits, proposals, reserved)
        if plan and plan.get("pilot", {}).get("status") == "failed":
            stop = "calibration_failed"
        started = perf_counter()
        if tuning and items and items[-1].get("implementation") == "triton":
            if items[-1].get("parent"):
                # A revision never creates a third configuration.
                stop = attempts[-1]["outcome"]
                if stop in MEASURED_OUTCOMES:
                    progress("direct_comparison", items[-1]["id"], attempts)
                    direct = compare(directory, plan, settings_for_pairs, attempts[-2:],
                                     live=lambda: comparison_inputs(attempts),
                                     closed=frozen or replay, restarts=restarts)
                    attempts[-1]["direct"] = direct
                    budget -= len(direct["pairs"])
                    stop = ("direct_restart_failed" if "failure" in direct else
                            "revision_complete" if direct["quality"]["status"] == "stable" else "measurement_unstable")
                break
            revision = schedule_revision(items[-1], history[-1], plan["compiler"], limits, attempts, budget,
                                         sm_count=plan.get("sm_count"))
            if revision["next_block"]:
                generation_start = perf_counter()
                options = [revise(items[-1], revision["next_block"])]
                generation_ms = (perf_counter()-generation_start)*1000
                stop, model_turn = None, False
            elif stop:
                stop = revision["reason"]
        number = len(attempts) + 1
        authorized = agent and (number == 1 or number == 2 and agent["strategy"] == "feedback")
        if stop:
            if guided and authorized:
                skips.append(dict(turn=number, reason=stop))
            break
        folder = directory / "trials" / f"{number:02d}"
        closed = frozen or (directory / "trials" / f"{number+1:02d}").exists()
        identity = [context, number, budget, [row["candidate_id"] for row in attempts]]
        if policy:
            first = options[0]["id"]
            reason = "static_order"
            if options[0].get("strategy") == "change_block":
                reason = revision["reason"]
            elif tuning and options[0].get("implementation") == "triton":
                reason = "fuse_visible_chain"
            elif adaptive and history:
                options, reason = adapt(source, catalog, options, history, model_turn, legacy=plan["contract"] == 4)
            trigger = hypotheses.call_reason(options, history, plan) if guided and authorized else None
            if guided and authorized and not trigger:
                skips.append(dict(turn=number, reason="failed_check" if history else "single_route"))
            elif authorized:
                payload = hypotheses.request(source, goal, visible, options, budget, plan, history, decisions)
                if guided:
                    payload.update(used_pairs=sum(len(trial_pairs(t)) for t in attempts), trigger=trigger)
                step = hypotheses.decide(directory, stage, closed or folder.exists(), plan, settings, journal,
                                         backend, payload, number)
                if guided:
                    step["trigger"] = trigger
                decisions.append(step)
                if step["selected"] == "stop":
                    stop = "agent_stop"
                    break
                options = sorted(options, key=lambda item: item["id"] != step["selected"])
                reason = "agent_choice" if step["audit"]["status"] == "validated" else "agent_fallback"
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
            if options[0].get("strategy") == "change_block":
                action["generation_ms"] = generation_ms
            return action

        decision_ms = (perf_counter() - started) * 1000
        action, _ = stage(folder / "choice.json", turn_identity, select, closed=closed)
        if policy and action["decision"] != decision:
            raise ValueError("decision differs from preceding visible evidence or budget")
        candidate = checked_choice(action, options, model_turn, settings["mode"], number, proposal_plan)
        if ((candidate.get("strategy") == "change_block") != ("generation_ms" in action)
                or "generation_ms" in action and not valid_time(action["generation_ms"])):
            raise ValueError("invalid revision generation cost")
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
            fact = observation(candidate, action, trial, code, observed, include_grid=plan["contract"] >= 15)
            identity = (fact.get("backend"), fact["ast_sha256"])
            if fact["ast_sha256"] and identity in {(r.get("backend"), r["ast_sha256"]) for r in history}:
                raise ValueError("duplicate candidate AST")
            record, _ = stage(folder / "feedback.json", fingerprint([key, trial, action]),
                              lambda: dict(fact=fact, processing_ms=decision_ms + (perf_counter()-started)*1000,
                                           trace_ms=observed["trace_wall_ms"] if observed else 0), closed=closed)
            if (fingerprint(fact) != fingerprint(record["fact"]) or record["trace_ms"] != (observed["trace_wall_ms"] if observed else 0)
                    or not all(valid_time(record[k]) for k in ("processing_ms", "trace_ms"))):
                raise ValueError("feedback differs from measured visible facts")
            history.append(record["fact"])
    if policy and {p.name for p in (directory / "trials").glob("*") if p.is_dir()} != {
            f"{i+1:02d}" for i in range(len(attempts))}:
        raise ValueError("unexpected trial outside visible search")
    progress("reviewing", None, attempts)
    denied = stop in ("direct_restart_failed", "measurement_unstable")
    ranked = [] if denied else podium(attempts)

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
        if tuning:
            freeze.update(revision=revision, comparison=fingerprint(direct))
            if agent:
                freeze["agent_sha256"] = fingerprint(decisions)
                extra["agent_decisions"] = decisions
                if guided:
                    extra["agent_skips"] = skips
                    freeze["skips"] = skips
            if (directory / "check-direct.json").exists() != bool(direct and "failure" not in direct):
                raise ValueError("unexpected direct comparison evidence")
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
                                     closed=screened)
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
        if direct and ranked and ranked[0] is attempts[-1] and attempts[-2] in ranked and not all_faster({"direct": direct}):
            ranked = [t for t in ranked if t is not attempts[-1]]
        if unstable:
            stop = unstable
        extra.update(freeze=freeze, released=unspent, feedback=history)
    winner = ranked[0] if ranked and not review["withheld"] else None
    if tuning:
        selected = winner["candidate_id"] if winner else None
        lock = dict(selected=selected, screening=fingerprint(attempts), stop=stop)
        sealed, _ = stage(winner_path, fingerprint([context, lock]),
                          lambda: dict(lock, wall_ms=(perf_counter()-started_at)*1000 if started_at else None),
                          closed=final_done)
        wall = sealed["wall_ms"]
        if sealed != dict(lock, wall_ms=wall) or wall is not None and not valid_time(wall):
            raise ValueError("winner changed after screening")
        extra.update(frozen_winner=selected, search_wall_ms=wall)
    return {"attempts": attempts, "choices": choices, "review": review, "stop": stop, "remaining_budget": budget,
            "selected": winner["candidate_id"] if winner else None, **extra}
