"""Visible-only observations and deterministic decisions. No device or model access."""

from hashlib import sha256
from statistics import median

from .pair import fingerprint
from .source_execution import execution_facts, execution_signature
from .source_generation import apply_edits, ast_id
from .source_runtime import execution_totals


def combine(source, left, right, known):
    """Compose two independent, already bound CSE sites on original UTF-8 coordinates."""
    if not all(r.get("direct_inputs") and r["strategy"].startswith("reuse_") for r in (left, right)):
        return
    if not (left["lines"][1] < right["lines"][0] or right["lines"][1] < left["lines"][0]):
        return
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


def adapt(source, catalog, options, history, model_turn):
    last = history[-1]
    outcome = last["outcome"]
    if model_turn:
        return options, "reserved_proposal_with_feedback"
    if outcome in ("passed", "within_noise") and not last.get("execution", {}).get("same_signature"):
        rows = catalog["eligible"]
        parent = next((r for r in rows if r["id"] == last["candidate_id"]), None)
        known = {r.get("ast_sha256") for r in rows + history} | {ast_id(source)}
        if parent:
            for other in options:
                combined = combine(source, parent, other, known)
                if combined:
                    action = "extend_visible_gain" if outcome == "passed" else "amplify_below_noise"
                    return [combined, *options], action
    if outcome == "passed":
        return options, "retain_best_explore_alternative"
    reason = {"correctness_failed": "avoid_failed_contract", "regression": "switch_after_regression",
              "within_noise": "change_execution_path"}.get(outcome, "try_independent_alternative")
    prior = set(last["opportunities"])
    return sorted(options, key=lambda r: (bool(prior.intersection(r["opportunities"])),
                                          r["strategy"] == last["strategy"])), reason


def trace_summary(trace, plan, trial):
    scene = trace["scenarios"]["visible"]
    if (list(trace["scenarios"]) != ["visible"] or scene["input_sha256"] != plan["input_digests"]["visible"]
            or scene["baseline"]["sha256"] != plan["source_sha256"]
            or scene["candidate"]["sha256"] != trial["candidate_sha256"]):
        raise ValueError("feedback trace does not match visible inputs or code")
    for role in ("baseline", "candidate"):
        observed = scene[role]
        totals = execution_totals(observed["activities"])
        if any(observed[k] != v for k, v in totals.items()):
            raise ValueError("execution feedback differs from recorded activities")
    return {"same_signature": execution_signature(scene["baseline"]) == execution_signature(scene["candidate"]),
            "facts": execution_facts(trace), "scope": trace["scope"]}


def paired_facts(row):
    return {"verdict": row["verdict"], "deltas_ms": row["deltas_ms"], "threshold_ms": row["threshold_ms"],
            "median_delta_ms": median(row["deltas_ms"])}


def observation(item, choice, trial, code, trace, plan):
    proposal = choice.get("proposal") or {}
    audit = choice["audit"] or {}
    row = dict(candidate_id=item["id"], origin=item["origin"], strategy=item["strategy"],
               opportunities=item["opportunities"], hypothesis=proposal.get("hypothesis", item.get("hypothesis")),
               evidence=choice.get("evidence", proposal.get("fact_ids", [])),
               candidate_sha256=trial["candidate_sha256"], ast_sha256=ast_id(code) if code else None,
               outcome=trial["outcome"], check=trial["correctness"].get("visible"))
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
    if trace:
        row["execution"] = trace_summary(trace, plan, trial)
    return {**row, "id": fingerprint(row)}
