from kernelagent.agent.feedback import public_history
from kernelagent.analysis.execution import private_scenarios
from kernelagent.analysis.graph import VERSION, analyze, ranking, valid_time
from kernelagent.benchmarking.pair import fingerprint
from kernelagent.optimization.generation import apply_edits, ast_id, generation_catalog
from kernelagent.optimization.proposals import apply_proposal, context_record, proposal_request, validate_edit
from kernelagent.optimization.rules import parse_entry, rewrite_source
from kernelagent.runtime import inductor as engine
from kernelagent.runtime.inputs import guard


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
        return engine.expand(catalog, plan, visible, source) if "probe" in plan else catalog
    order = {item["id"]: i for i, item in enumerate(ranked)}
    eligible.sort(key=lambda c: order[c["opportunities"][0]] if c["opportunities"] else len(order))
    if eligible and eligible[0]["opportunities"]:
        catalog.update(selected=eligible[0]["id"], reason="highest ranked linked opportunity")
    elif ranked and not eligible:
        catalog["reason"] = "structural opportunities found without an eligible measured rewrite"
    return proposal_catalog(catalog, proposal, plan["limits"]["max_candidates"])


def pair_binding(context, candidate, code_hash, label, digests, check, settings, contract):
    binding = dict(candidate_id=candidate, candidate_sha256=code_hash, input_sha256=digests,
                   condition_sha256=context, scenario=label)
    if "execution" in check:
        binding.update(execution_id=fingerprint(check),
                       calls_per_arm=engine.calls_per_arm(settings))
    if contract >= 18:
        binding["interval"] = dict(mode="entry", calls_per_sample=settings["block_size"], copy_inputs=False)
    return binding


def implementation(source, entry, item, rewrites):
    key = item.get("implementation", item["id"])
    if key == "triton":
        from kernelagent.optimization.fusion import emit
        return emit(item["program"])
    if key == "original":
        return source
    return apply_edits(source, item["edits"]) if "edits" in item else rewrite_source(source, entry, rewrites[key])


def verify_catalog(stored, expected):
    # Early dual-stage archives used the single-stage caption. Programs and identities still match exactly.
    if (stored.get("reason") == "fuse one last-axis reduction per row"
            and expected.get("reason") == "fuse two dependent last-axis reductions per row"):
        expected["reason"] = stored["reason"]
    if "generation" in expected:
        expected["analysis_ms"] = stored["analysis_ms"]
        if not valid_time(expected["analysis_ms"]):
            raise ValueError("invalid generation time")
    if "generation_ms" in expected.get("compiler", {}):
        elapsed = stored["compiler"]["generation_ms"]
        if not valid_time(elapsed):
            raise ValueError("invalid kernel generation time")
        expected["compiler"]["generation_ms"] = elapsed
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
        plan = {k: v for k, v in plan.items() if k not in ("environment", "probe", "pilot")}
    return fingerprint(plan)
