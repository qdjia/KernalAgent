"""Visible-only observations and deterministic decisions. No device or model access."""

from hashlib import sha256
from statistics import median

from kernelagent.benchmarking.pair import fingerprint
from kernelagent.benchmarking.quality import intervals
from kernelagent.analysis.execution import execution_facts, same_execution
from kernelagent.optimization.generation import apply_edits, ast_id

MEASURED_OUTCOMES = ("passed", "within_noise", "regression", "not_amortized")


def revision_pairs(full_trial):
    """One more two-scene trial and one Visible head-to-head."""
    return full_trial + full_trial // 2


def schedule_revision(parent, fact, policy, limits, attempts, available, *, sm_count=None):
    """Only a committed Visible observation may open one more launch configuration."""
    program = parent["program"]
    launch = program.get("visible")
    block = launch["block"] if launch else program["config"]["block"]
    n = parent["elements"]
    grid = launch["grid"] if launch else (n + block - 1) // block
    strategy = policy["kernel_search"]
    need = revision_pairs(limits["pairs_per_candidate"])
    decision = dict(parent=parent["id"], evidence=fact["id"], block=block, grid=grid, elements=n,
                    policy=strategy, available=available, required=need, next_block=None)
    outcome = fact["outcome"]
    if outcome not in MEASURED_OUTCOMES:
        reason = outcome
    elif launch:
        reason = "fixed_row_schedule"
    elif strategy == "single":
        reason = "single_shot"
    elif len(attempts) >= limits["max_candidates"]:
        reason = "candidate_limit"
    elif sum("economics" in t for t in attempts) >= policy["limit"]:
        reason = "compile_budget"
    elif available < need:
        reason = "pair_budget"
    elif strategy == "fixed":
        reason = "fixed_order"
        decision["next_block"] = 512
    else:
        row = fact["timing"]
        calls = policy["expected_calls"]
        # Upper bound even if a revision took zero time. Prior work is a proxy
        # for the next experiment's cost, never a target to recover.
        check = fact["check"]["execution"]
        proxy = check["elapsed_ms"] + sum(p["gpu_wall_ms"] for p in attempts[-1]["measurements"]["visible"]["pairs"])
        headroom = min(row["candidate_ms"], row["baseline_ms"])
        decision.update(cost_proxy_ms=proxy, headroom_ms=headroom)
        if calls is not None and calls * headroom <= proxy:
            reason = "insufficient_horizon"
        elif headroom <= row["threshold_ms"]:
            reason = "below_resolution"
        elif policy["version"] >= 8:
            # A grid smaller than the SM count cannot issue a program on every SM.
            # This is an exploration condition, not an occupancy measurement.
            decision["sm_count"] = sm_count
            if calls is None:
                reason = "unknown_horizon"
            elif grid < sm_count and (n + 127) // 128 > grid:
                reason = "explore_underfilled_grid"
                decision["next_block"] = 128
            else:
                reason = "no_grid_shortfall"
        elif grid == 1 or outcome == "passed" and row["speedup"] >= 4:
            reason = "retain_no_clear_target"
        elif grid < 256:
            reason = "explore_more_programs"
            decision["next_block"] = 128
        else:
            reason = "explore_fewer_programs"
            decision["next_block"] = 512
    return dict(decision, reason=reason)


def combine(source, left, right, known, *, legacy=False):
    """Compose two independent, already bound CSE sites on original UTF-8 coordinates."""
    if not all(r.get("direct_inputs") and r["strategy"].startswith("reuse_") for r in (left, right)):
        return
    if not (left["lines"][1] < right["lines"][0] or right["lines"][1] < left["lines"][0]):
        return
    if not legacy and right["lines"] < left["lines"]:
        left, right = right, left
    edits = left["edits"] + right["edits"]
    # Both insertions would introduce the same fresh name. Rebind the second only.
    if all(any(a == b for a, b, _ in r["edits"]) for r in (left, right)):
        name = next(text.split()[0] for a, b, text in right["edits"] if a == b)
        fresh = name + "_"
        while fresh in source:
            fresh += "_"
        edits = left["edits"] + [(a, b, fresh + text[len(name):]) for a, b, text in right["edits"]]
    edits = sorted(edits, key=lambda e: (e[0], e[1]), reverse=True)
    if any(b > start for (start, _, _), (_, b, _) in zip(edits, edits[1:])):
        return
    code = apply_edits(source, edits)
    key = ast_id(code)
    if key in known:
        return
    return dict(left, id="combined-" + key[:12], strategy="combine_reuse", edits=edits,
                source_sha256=sha256(code.encode()).hexdigest(),
                ast_sha256=key, opportunities=left["opportunities"] + right["opportunities"],
                lines=[min(left["lines"][0], right["lines"][0]), max(left["lines"][1], right["lines"][1])],
                evidence=left["evidence"] + right["evidence"], top_hotspots=left["top_hotspots"] + right["top_hotspots"],
                hypothesis="Remove both independent repeats without changing casts or returned storage",
                cuda_us_by_case={"visible": sum(r["cuda_us_by_case"]["visible"] for r in (left, right))})


def adapt(source, catalog, options, history, model_turn, *, legacy=False):
    last = history[-1]
    outcome = last["outcome"]
    if model_turn:
        return options, "reserved_proposal_with_feedback"
    # Prefer independent regions over retrying the same failed intervention.
    # Keep retries available when alternatives have been exhausted.
    avoid = {(r["strategy"], region) for r in history[:-1] for region in r["opportunities"]
             if r["outcome"] in ("correctness_failed", "regression") or r.get("execution", {}).get("same_signature")}
    if avoid and not legacy:
        fresh = [r for r in options if not any((r["strategy"], region) in avoid for region in r["opportunities"])]
        if fresh and len(fresh) != len(options):
            return fresh + [r for r in options if r not in fresh], "prioritize_untried_regions"
    rows = catalog["eligible"]
    parents = {r["id"]: r for r in rows if r.get("direct_inputs")}
    known = {r.get("ast_sha256") for r in rows + history} | {ast_id(source)}
    # Prefer a demonstrated visible gain to an inconclusive most recent edit.
    prior = [r for r in history[:-1] if r["outcome"] == "passed"] if not legacy and "timing" in last else []
    anchors = sorted(prior + [last], key=lambda r: -r["timing"]["speedup"] if r["outcome"] == "passed" else 0)
    for fact in anchors:
        parent = parents.get(fact["candidate_id"])
        if not parent or fact["outcome"] not in ("passed", "within_noise") or fact.get("execution", {}).get("same_signature"):
            continue
        for other in options:
            combined = combine(source, parent, other, known, legacy=legacy)
            if combined:
                combined["parent"] = fact["candidate_id"]
                action = "extend_visible_gain" if fact["outcome"] == "passed" else "amplify_below_noise"
                return [combined, *options], action
    if outcome == "passed":
        return options, "retain_best_explore_alternative"
    reason = {"correctness_failed": "avoid_failed_contract", "regression": "switch_after_regression",
              "within_noise": "change_execution_path"}.get(outcome, "try_independent_alternative")
    prior = set(last["opportunities"])
    return sorted(options, key=lambda r: (bool(prior.intersection(r["opportunities"])),
                                          r["strategy"] == last["strategy"])), reason


def paired_facts(row):
    return {"verdict": row["verdict"], "deltas_ms": row["deltas_ms"], "threshold_ms": row["threshold_ms"],
            "median_delta_ms": median(row["deltas_ms"])}


def observation(item, choice, trial, code, trace, *, include_grid=False):
    proposal = choice.get("proposal") or {}
    audit = choice["audit"] or {}
    row = dict(candidate_id=item["id"], origin=item["origin"], strategy=item["strategy"],
               opportunities=item["opportunities"], hypothesis=proposal.get("hypothesis", item.get("hypothesis")),
               evidence=choice.get("evidence", proposal.get("fact_ids", [])),
               candidate_sha256=trial["candidate_sha256"], ast_sha256=ast_id(code) if code else None,
               outcome=trial["outcome"], check=trial["correctness"].get("visible"))
    if "economics" in trial:
        row.update(backend="triton" if item.get("implementation") == "triton" else "inductor", economics=trial["economics"].get("visible"))
    if "elements" in item:
        if include_grid:
            row["elements"] = item["elements"]
        program = item["program"]
        row.update(block=program.get("visible", program["config"])["block"], parent=item.get("parent"))
    if proposal:
        row["edit"] = {k: proposal[k] for k in ("start_line", "end_line", "replacement")}
    elif not code:
        row["rejection"] = choice.get("keep_original") or audit.get("detail") or audit["reason"]
    else:
        row["lines"] = item["lines"]
        if "edits" in item:
            row["edits"] = item["edits"]
    if trial["measurements"]:
        result = trial["measurements"]["visible"]
        row["timing"] = dict(paired_facts(result), baseline_ms=result["baseline_ms"], candidate_ms=result["candidate_ms"],
                             speedup=result["speedup"], quality=result["quality"]["status"],
                             issues=sorted({issue["kind"] for issue in result["quality"]["issues"]}))
        if "host_ms" in result["pairs"][0]:
            row["timing"]["intervals"] = {arm: intervals(result["pairs"], arm) for arm in ("baseline", "candidate")}
    if trace is not None:
        scene = trace["scenarios"]["visible"]
        row["execution"] = {"same_signature": same_execution(scene["baseline"], scene["candidate"]),
                            "facts": execution_facts(trace), "scope": trace["scope"]}
    return {**row, "id": fingerprint(row)}


def public_history(history):
    """Exclude execution identities, which also commit to private inputs and run IDs."""
    rows = []
    for row in history[-2:]:
        if row.get("backend"):
            check = row["check"]
            info = {k: v for k, v in check["execution"].items() if k != "identity"}
            public = {k: check[k] for k in ("passed", "kind", "max_abs_error", "rtol", "atol") if k in check}
            row = dict(row, check=dict(public, execution=info))
            row.pop("id")
            row["id"] = fingerprint(row)
        rows.append(row)
    return rows
