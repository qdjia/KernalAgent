import math
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile
from zlib import error as ZlibError
from kernelagent.agent.search import score, search, search_costs, search_limits, visible_score
from kernelagent.analysis.execution import execution_facts, private_scenarios, validate_execution
from kernelagent.analysis.graph import valid_time
from kernelagent.benchmarking.experiment import load_object
from kernelagent.benchmarking.pair import fingerprint
from kernelagent.capture.replay import captured_digests
from kernelagent.evidence.portfolio import sha256, verify_manifest
from kernelagent.evidence.report import decision_reason, report_heading, search_report
from kernelagent.optimization.catalog import (implementation, model_guidance, pair_binding, profile_identity,
                                              rejected_trial, search_catalog, verify_catalog)
from kernelagent.optimization.generation import ast_id
from kernelagent.optimization.proposals import (apply_proposal, context_record, proposal_request, validate_edit,
                                                visible_evidence)
from kernelagent.optimization.reduction import verify_specializations
from kernelagent.optimization.rules import find_rewrites, rewrite_source
from kernelagent.runtime import inductor as engine
from kernelagent.runtime.inputs import validate_inputs, validation_case, witness_plan
from kernelagent.runtime.trials import (all_faster, calibrate_timing, legacy_context, pair_schedule, paired_statistics, trial_pairs,
                                        read_checkpoint, verify_bound_pair, verify_candidate_files,
                                        verify_check, verify_measurements, verify_pair_samples)


@contextmanager
def open_source_evidence(path):
    if isinstance(path, Path) and path.is_dir():
        if not (path / "evidence.zip").is_file():
            yield path, verify_source_evidence(path)
            return
        path = path / "evidence.zip"
    with TemporaryDirectory(prefix="ka-source-") as temporary:
        folder = Path(temporary)
        try:
            with ZipFile(path) as package:
                package.extractall(folder)
            proof = verify_source_evidence(folder)
        except (BadZipFile, ZlibError, EOFError, FileNotFoundError, KeyError, IndexError, TypeError) as exc:
            raise ValueError(f"invalid source archive ({type(exc).__name__})") from exc
        yield folder, proof


def verify_source_evidence(bundle):
    bundle = bundle.resolve()
    names = verify_manifest(bundle)
    summary = load_object(bundle / "summary.json")
    for path, key in (("original.py", "source_sha256"), ("input-spec.json", "inputs_sha256")):
        if sha256(bundle / path) != summary[key]:
            raise ValueError(f"sealed input fingerprint differs: {path}")
    if summary.get("search_version") == 2:
        return verify_search(bundle, summary, names)
    if "timing_comparison" in summary:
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


def verify_trial(bundle, trial, item, syntax, code, filename, plan, context, inputs, cases, pair_names, restarts=None):
    folder, candidate = trial["folder"], trial["candidate_id"]
    if "direct" in trial:
        raise ValueError("direct comparison must be sealed separately from the trial")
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
            kernel = engine.symbol(candidate)
            engine.validate_preparation(check, check_id, case=validation, legacy=legacy, kernel=kernel)
            records = list(engine.restart_records(bundle / folder, validation, check_id, legacy=legacy, kernel=kernel))
            for _, restart in records:
                verify_check(case, restart, inputs)
            if restarts is not None:
                restarts.update(records)
            if engine.restart_failure(records, check["execution"].get("binary") if plan["contract"] >= 11 else None) != failure:
                raise ValueError("trial contradicts sealed runtime rebuild")
        if not failure and label not in measurements:
            continue
        binding = pair_binding(context, candidate, trial["candidate_sha256"], label, digests, check, inputs, plan["contract"])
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


def verify_cost_scope(summary, plan, restarts, bundle=None):
    """Compare only serial, non-overlapping intervals. Final runs after the winner lock."""
    wall, elapsed = summary["search_wall_ms"], summary["elapsed_current_process_ms"]
    reused, count = summary["reused_pairs"], summary["completed_pairs"]
    if (type(count) is not int or type(reused) is not int or not 0 <= reused <= count or not valid_time(elapsed)
            or wall is not None and not valid_time(wall)):
        raise ValueError("invalid search time or reused pair count")
    trials = summary["attempts"]
    pairs = [p for t in trials for p in trial_pairs(t)]
    # Selection is executed in trial order, after every Visible and direct pair.
    pairs.sort(key=lambda p: p["binding"]["scenario"] == "selection")
    if plan["contract"] >= 13:
        scope = summary["process_scope"]
        prefix = {p["evidence"] for p in pairs[:reused]}
        if (summary["reused_sha256"] != fingerprint(sorted(prefix))
                or scope not in ("continuous", "resumed", "after_winner")
                or scope == "continuous" and (reused or wall is None)
                or scope == "resumed" and wall is not None
                or scope == "after_winner" and reused != count):
            raise ValueError("process scope differs from committed pair prefix")
    else:
        # v12 did not identify publication after a restart. All pairs may predate it.
        scope = "continuous" if wall is not None and not reused and count else "unknown"
    # One microsecond covers rounding of millisecond perf_counter differences.
    tol = 0.001
    final = summary["final_validation"]
    final_ms = final["elapsed_ms"] if "check" in final else 0
    if not valid_time(final_ms) or final_ms + tol < final.get("check", {}).get("execution", {}).get("elapsed_ms", 0):
        raise ValueError("final validation time below its preparation cost")
    # The child measures first/remaining calls before the separate validation loop.
    fresh = summary.get("deployment", {}).get("fresh_process")
    deployment_ms = 0
    if fresh and "estimate" in fresh:
        deployment_ms = fresh["eager_ms"] + fresh["compiled_ms"] + sum(
            row["validation"]["elapsed_ms"] for row in fresh["observed"]["rows"].values())
    minimum = sum(p["gpu_wall_ms"] for p in pairs[reused:])
    calls = [d["audit"] for d in summary.get("agent_decisions", [])]
    turns = summary.get("reused_turns", [])
    if (("agent" in plan) != ("reused_turns" in summary) or any(type(t) is not int for t in turns)
            or turns != [c["turn"] for c in calls[:len(turns)]]
            or scope == "continuous" and turns or scope == "after_winner" and len(turns) != len(calls)):
        raise ValueError("invalid model call reuse")
    model_ms = [c["elapsed_ms"] for c in calls]
    minimum += sum(ms for ms in model_ms[len(turns):] if ms is not None)
    if wall is not None:
        if restarts or reused not in (0, count):
            raise ValueError("continuous search conflicts with a restart")
        checks = [c for t in trials for c in t["correctness"].values() if "execution" in c]
        probe = plan["probe"]
        probe_ms = probe.get("inductor", probe).get("execution", {}).get("elapsed_ms", 0)
        serial = (summary["costs"]["gpu_wall_ms"] + plan.get("pilot", {}).get("wall_ms", 0)
                  + sum(c["execution"]["elapsed_ms"] for c in checks)
                  + probe_ms + sum(ms for ms in model_ms if ms is not None)
                  + summary["selection"]["analysis_ms"] + summary["compiler"]["generation_ms"])
        if wall + tol < serial:
            raise ValueError("search wall time below serial preparation and measurement costs")
        if scope == "continuous":
            minimum = wall
    # Before the winner checkpoint neither Final nor deployment can have run.
    if scope in ("continuous", "resumed"):
        minimum += final_ms + deployment_ms
    if plan["contract"] >= 14:
        prior = set(summary["reused_stages"])
        stages = {"probe.json": plan["probe"].get("inductor", {}).get("execution", {}).get("elapsed_ms", 0),
                  "selection.json": summary["selection"]["analysis_ms"] + summary["selection"]["compiler"]["generation_ms"]}
        # Reused decisions, checks and pairs must form one prefix, not arbitrary discounts.
        call_turns = {c["turn"] for c in calls}
        committed = [key in prior for key in stages]
        for scene in ("visible", "selection"):
            for index, trial in enumerate(trials, 1):
                if scene == "visible" and index in call_turns:
                    committed.append(index in turns)
                if scene in trial["correctness"]:
                    path = f"{trial['folder']}/check-{scene}.json"
                    stages[path] = trial["correctness"][scene].get("execution", {}).get("elapsed_ms", 0)
                    committed.append(path in prior)
                committed.extend(p["evidence"] in prefix for p in trial_pairs(trial)
                                 if (p["binding"]["scenario"] == "selection") == (scene == "selection"))
            if scene == "visible" and len(trials) + 1 in call_turns:  # Stop instead of starting another trial.
                committed.append(len(trials) + 1 in turns)
        stages.update({path.relative_to(bundle).as_posix(): c["execution"]["elapsed_ms"] for path, c in restarts.items()})
        for path in (bundle / "pairs").glob("pilot-*.json"):
            stages["pairs/" + path.name] = load_object(path)["result"]["gpu_wall_ms"]
        if scope == "after_winner":
            if not stages.keys() <= prior:
                raise ValueError("missing reused search stages after winner")
            if "check" in final:
                stages["check-final.json"] = final_ms
            if fresh or summary.get("deployment_failure"):
                stages["process.json"] = deployment_ms
        if (sorted(prior) != summary["reused_stages"] or not prior <= stages.keys()
                or scope == "continuous" and prior
                or "process.json" in prior and "check-final.json" not in prior
                or committed != sorted(committed, reverse=True)):
            raise ValueError("reused stages differ from process scope")
        if scope != "continuous":
            minimum += sum(ms for name, ms in stages.items() if name not in prior)
    if elapsed + tol < minimum:
        raise ValueError("process time below new search, final validation and deployment costs")


def verify_search(bundle, summary, names, *, publishing=False):
    def sealed(name, identity=None):
        return read_checkpoint(bundle / name, identity)

    plan = sealed("plan.json")
    context = fingerprint(plan)
    if "run_id" in plan and plan["run_id"] != summary["run_id"]:
        raise ValueError("run_id differs from sealed plan")
    if (type(plan["contract"]) is not int or not 2 <= plan["contract"] <= engine.POLICY_VERSION + 5
            or plan["contract"] != summary.get("contract", 2)):
        raise ValueError("search correctness contract differs")
    if any(plan[key] != summary[key] for key in ("source_sha256", "inputs_sha256", "entry", "runtime", "limits")):
        raise ValueError("source search plan differs from summary")
    if (("compiler" in plan) != (plan["contract"] >= 6) or ("probe.json" in names) != ("compiler" in plan)
            or "compiler" not in plan and any("/restart-" in name for name in names)):
        raise ValueError("missing compiler plan or probe")
    if "compiler" in plan:
        base = {k: v for k, v in plan.items() if k not in ("probe", "pilot")}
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
    if plan["contract"] >= 18 and plan["timing"] != {k: validated_inputs[k] for k in ("warmup", "samples", "block_size", "rounds")}:
        raise ValueError("measurement protocol differs")
    pilot_files = {name for name in names if name.startswith("pairs/pilot-")}
    if plan.get("compiler", {}).get("calibrate") and catalog["eligible"]:
        pilot = calibrate_timing(bundle, validated_inputs, fingerprint({k:v for k,v in plan.items() if k != "pilot"}))
        if (fingerprint(pilot) != fingerprint(plan["pilot"]) or pilot != summary["pilot"]
                or len(pilot_files) != pilot["pairs"]):
            raise ValueError("timing calibration differs from visible baseline")
        if pilot["selected"]:
            validated_inputs["block_size"] = pilot["selected"]
    elif pilot_files or "pilot" in plan or "pilot" in summary:
        raise ValueError("unexpected calibration")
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

    agent = plan.get("agent")
    if "agent" in plan and (plan["contract"] < 14 or agent["strategy"] not in ("planner", "feedback")
                            or not agent["model"] or plan["mode"] != "rules" or proposal_plan
                            or summary.get("intake", {}).get("request", {}).get("assist")):
        raise ValueError("invalid model authorization")
    replayed = search(bundle, catalog, limits, {"mode": plan["mode"]}, plan["goal"], context, None,
                      None, lambda *_: None, proposal_plan=proposal_plan, verify_restored=verify_saved,
                      settings_for_pairs=inputs, restarts=restarts,
                      plan=plan, source=syntax, visible=profiles[0], replay=True, model_evidence=(facts, layouts) if proposal_plan else None)
    decisions = replayed.get("agent_decisions", [])
    if (bool(agent) != ("agent_decisions" in summary) or
            ("agent_skips" in summary) != (bool(agent) and plan["contract"] >= 15) or
            {n for n in names if n.startswith("check-agent-")} != {f"check-agent-{d['audit']['turn']}.json" for d in decisions}):
        raise ValueError("unexpected agent evidence")
    if any(fingerprint(summary.get(key)) != fingerprint(value) for key, value in replayed.items() if key != "selected"):
        raise ValueError("search summary differs from replayed decisions, feedback or costs")
    if staged:
        cases["selection"] = plan["input_digests"]["selection"]
    if plan["contract"] >= 12:
        pair_names.update(p["evidence"] for t in replayed["attempts"] for p in t.get("direct", {}).get("pairs", []))
    review = replayed["review"]
    winner = next((t for t in attempts if t["candidate_id"] == replayed["selected"]), None)
    if ("final" in inputs) != ("input_digests" in plan) or ("intake" in summary) != ("intake_sha256" in plan):
        raise ValueError("input validation protocol differs")
    if "final" in inputs:
        from kernelagent.runtime.intake import verify_intake

        winner = verify_intake(bundle, plan, summary, cases, context, winner)
    programs = {i["id"]: i["program"] for i in catalog["eligible"] if i.get("strategy") == "row_fusion"}
    for trial in attempts:
        if program := programs.get(trial["candidate_id"]):
            checks = dict(trial["correctness"])
            final = summary["final_validation"]
            if final.get("candidate_id") == trial["candidate_id"]:
                checks["final"] = final["check"]
            verify_specializations(program, inputs, checks)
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
            summary["completed_pairs"] != len(pair_names) or pair_names | pilot_files != {name for name in names if "/pairs/" in name or name.startswith("pairs/")} or
            summary["costs"] != search_costs(attempts, summary["choices"], review, summary.get("intake"), decisions)):
        raise ValueError("final source search decision or cost differs")
    if set(restarts) != set(bundle.glob("trials/*/restart-*.json")):
        raise ValueError("unexpected runtime rebuild")
    if "compiler" in plan:
        costs = engine.accounting(plan, summary, restarts.values())
        if publishing:
            summary["compiler"] = costs
        elif summary.get("compiler") != costs:
            raise ValueError("compiler costs differ from trial records")
        if plan["contract"] >= 12:
            verify_cost_scope(summary, plan, restarts, bundle)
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


def revision_seed(path, plan, conditions):
    seed = plan["revision_seed"]
    if sha256(path) != seed["sha256"]:
        raise ValueError("revision seed archive fingerprint differs")
    with open_source_evidence(path) as (bundle, _):
        summary = load_object(bundle / "summary.json")
        trial = next(row for row in summary["attempts"] if row["candidate_id"] == seed["candidate_id"])
        choice = next(row for row in summary["choices"] if row["candidate_id"] == seed["candidate_id"])
        if (trial["outcome"] != "within_noise" or not choice["proposal"] or summary["run_id"] != seed["run_id"] or
                summary["proposal"]["holdouts"] != plan["holdouts"] or any(
                    summary[key] != conditions[key] for key in ("source_sha256", "inputs_sha256", "entry", "runtime"))):
            raise ValueError("revision requires a comparable, verified seed candidate with unconfirmed benefit")
        code = (bundle / trial["folder"] / "candidate.py").read_bytes().decode("utf-8")
        return trial, choice, load_object(bundle / "profile.json")["result"], code
TIMING = "untraced current-stream CUDA Events per call, elapsed block divided by its call count"


def frozen_sources(bundle, candidate=None, *, same=False):
    proof = verify_source_evidence(bundle)
    summary = load_object(bundle / "summary.json")
    if candidate is None:
        trial, = summary["attempts"]
    else:
        trial = next(row for row in summary["attempts"] if row["candidate_id"] == candidate)
    if not trial["measurements"]:
        raise ValueError("frozen timing comparisons require an already measured source candidate")
    baseline = bundle / "original.py"
    patch = baseline if same else bundle / trial["folder"] / "candidate.py"
    identity = {"run_id": proof["run_id"], "entry": summary["entry"], "source_sha256": sha256(baseline),
                "inputs_sha256": summary["inputs_sha256"], "candidate_id": "identical" if same else trial["candidate_id"],
                "candidate_sha256": sha256(patch)}
    return identity, {"baseline": baseline, "candidate": patch}, bundle / "input-spec.json"


def binding(plan, label, digests):
    return {"candidate_id": plan["origin"]["candidate_id"], "candidate_sha256": plan["origin"]["candidate_sha256"],
            "scenario": label, "input_sha256": digests, "condition_sha256": fingerprint(plan)}


def verify_timing_run(bundle, summary, names):
    conditions = summary["timing_comparison"]
    origin = conditions["origin"]
    code = (bundle / "original.py").read_bytes().decode("utf-8")
    raw = load_object(bundle / "input-spec.json")
    settings = validate_inputs({**raw, "block_size": conditions["block_size"]}, code, origin["entry"])
    if (settings != summary["inputs"] or summary["run_id"] != conditions["run_id"] or
            sha256(bundle / "candidate.py") != origin["candidate_sha256"] or summary["model_calls"] != 0 or
            any(origin[key] != summary[key] for key in ("source_sha256", "inputs_sha256", "entry")) or
            read_checkpoint(bundle / "plan.json", fingerprint(conditions)) != conditions or conditions["timing"] != TIMING):
        raise ValueError("frozen timing run differs from its plan")
    if conditions["case"] == "negative" and origin["candidate_sha256"] != origin["source_sha256"]:
        raise ValueError("negative control must use identical code")
    if set(summary["measurements"]) != {case["name"] for case in settings["scenarios"]}:
        raise ValueError("timing run lacks scenarios")
    wall, files = 0.0, set()
    for case in settings["scenarios"]:
        label = case["name"]
        result = summary["measurements"][label]
        digests = captured_digests(case) if "capture" in case else result["pairs"][0]["binding"]["input_sha256"]
        identity = binding(conditions, label, digests)
        verify_measurements(bundle, result, identity, settings, files, quality=bool(conditions.get("quality_version")))
        for pair in result["pairs"]:
            wall += pair["gpu_wall_ms"]
        check = read_checkpoint(bundle / f"check-{label}.json", fingerprint(identity))
        if check != summary["correctness"][label] or not check["passed"]:
            raise ValueError(f"invalid timing correctness evidence: {label}")
    if files != {name for name in names if name.startswith("pairs/")} or len(files) != summary["completed_pairs"]:
        raise ValueError("counted pairs differ from the timing run")
    if not math.isclose(wall, summary["pair_wall_ms"]):
        raise ValueError("timing wall cost differs from the pairs")
    if summary["recommended"] != all_faster(summary["measurements"]):
        raise ValueError("recommended patch differs from the timing comparisons")
    return {"run_id": summary["run_id"], "pairs": len(files), "verified_files": len(names), "recommended": summary["recommended"]}
