import hashlib
from pathlib import Path
from time import perf_counter
from kernelagent.agent.decision import CallJournal
from kernelagent.agent.model_api import model_settings
from kernelagent.agent.search import CONTRACT, podium, score, search, search_costs, search_limits, visible_score
from kernelagent.analysis.execution import execution_comparison, private_scenarios, validate_execution
from kernelagent.analysis.graph import ranking
from kernelagent.benchmarking.experiment import load_object, save_result, save_text
from kernelagent.benchmarking.pair import execution_lock, fingerprint
from kernelagent.evidence.report import search_report
from kernelagent.evidence.verify import revision_seed, verify_search, verify_trial
from kernelagent.optimization.catalog import (implementation, model_guidance, pair_binding, profile_identity,
                                              rejected_trial, search_catalog, verify_catalog)
from kernelagent.optimization.generation import ast_id
from kernelagent.optimization.proposals import apply_proposal, propose, visible_evidence
from kernelagent.optimization.rules import find_rewrites
from kernelagent.runtime import deployment, inductor as engine
from kernelagent.runtime.inputs import (InvalidInput, load_entry, materialize_cases, measure_entry, validation_case,
                                        witness_plan)
from kernelagent.runtime.trials import (cached, calibrate_timing, check_candidate, freeze_text, measure_pairs, pair_schedule,
                                        profile_baseline, read_checkpoint, read_source_job,
                                        save_candidate, sysinfo, trial_pairs, verify_check)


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
    with execution_lock(directory / "optimization.lock"), execution_lock(Path.home() / ".kernelagent/gpu-benchmark.lock"), torch.no_grad():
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
        agent = job.get("agent")
        if agent:
            conditions["agent"] = agent
        independent = "final" in inputs_settings
        if independent:
            from kernelagent.runtime.intake import commitments, final_validation, verified_final

            if "intake_sha256" in job:
                intake = load_object(directory / "intake.json")["result"]
                conditions["intake_sha256"] = job["intake_sha256"]
                conditions["input_digests"] = intake["digests"]
            else:
                conditions["input_digests"] = commitments(inputs_settings)
        if "compiler" in job:
            if not (staged and independent):
                raise ValueError("compiled search requires independent staged inputs")
            if job["compiler"]["version"] not in range(3, engine.POLICY_VERSION + 1):
                raise ValueError("legacy compile checks are replay-only; submit a new run")
            if job["compiler"]["version"] >= 8:
                conditions["sm_count"] = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
            conditions.update(contract=job["compiler"]["version"] + 5, compiler=job["compiler"],
                              alternates=witness_plan(inputs_settings, conditions["input_digests"]))
            if conditions["contract"] >= 18:
                conditions["timing"] = {k: inputs_settings[k] for k in ("warmup", "samples", "block_size", "rounds")}
        context = fingerprint(conditions)
        path = directory / "selection.json"
        if stored_plan is not None:
            if profile_identity(stored_plan) != context:
                raise ValueError("stored plan differs from current search conditions")
        elif path.exists():
            raise ValueError("missing plan for frozen candidates")
        elif "compiler" not in conditions:
            cached(plan_path, context, lambda: conditions)
        resumed = (directory / "profile.json").exists()
        winner_committed = (directory / "check-winner.json").exists()
        if conditions["contract"] >= 14:
            prior = sorted(p.relative_to(directory).as_posix() for pattern in (
                "probe.json", "selection.json", "trials/*/check-*.json", "trials/*/restart-*.json",
                "pairs/pilot-*.json", "check-final.json", "process.json") for p in directory.glob(pattern))
        if not path.exists() and (directory / "trials").exists():
            raise ValueError("missing candidate catalog for stored trials")
        if not resumed and (path.exists() or stored_plan and "compiler" in conditions):
            raise ValueError("missing profile for stored candidate catalog")
        seed = revision_seed(directory / "seed.zip", proposal_plan, conditions) if proposal_plan and proposal_plan.get("revision_seed") else None
        present = {path.relative_to(directory).as_posix() for path in directory.glob("trials/*/pairs/*.json")}
        present.update("pairs/" + p.name for p in (directory / "pairs").glob("direct-*.json"))
        committed = set(present)

        def progress(stage, current=None, attempts=()):
            save_result(directory / "progress.json", {"stage": stage, "current_candidate": current, "attempted_candidates": len(attempts),
                        "validated_candidates": [trial["candidate_id"] for trial in podium(attempts)],
                        "completed_pairs": len(committed), "remaining_budget": limits["pair_budget"] - len(committed),
                        "total_pairs": limits["pair_budget"], "reused_pairs": len(present)})

        if not resumed:
            progress("profiling")
        journal = CallJournal(directory / "journal.sqlite3", job["run_id"])
        model_mode = job["mode"]
        request = job.get("intake", {})
        if request.get("version") == 1 and request["assist"] and model_mode == "planner":
            # Legacy --assist-inputs implicitly enabled planner. Never infer consent on resume.
            model_mode = "rules"
        if proposal_plan and proposal_plan["frozen"]:
            model_mode = "rules"
        elif agent or proposal_plan and model_mode == "rules":
            # Load the endpoint without granting authorization to the separate ranker.
            model_mode = "planner"
        calls = limits["max_candidates"] if model_mode != "rules" else 0
        if agent:
            prior_turns = [r["turn"] for r in journal.records() if r["role"] == "planner"]
            calls = 2 if agent["strategy"] == "feedback" else 1
        model = model_settings(model_mode, timeout=75, planner_calls=calls,
                               planner_model=agent["model"] if agent else None,
                               max_tokens=1024 if agent else 1200 if proposal_plan else 512,
                               reviewer_calls=int(model_mode in ("adaptive", "planner+reviewer")))
        if agent or proposal_plan and not proposal_plan["frozen"]:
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
                lambda: dict(passed=False, kind=skip, reason=skip) if skip else engine.probe_plan(conditions))
            engine.check_policy(conditions, catalog, profiles)
            start = perf_counter()
            catalog = engine.expand(catalog, conditions, profiles, source)
            if conditions["contract"] >= 10:
                catalog["compiler"]["generation_ms"] = (perf_counter() - start) * 1000
            if conditions["compiler"].get("calibrate") and catalog["eligible"]:
                progress("calibrating")
                pilot = calibrate_timing(directory, inputs_settings, fingerprint(conditions),
                                         None if stored_plan else baseline, cases[0][1], measure=measure)
                conditions["pilot"] = pilot
                if pilot["selected"]:
                    inputs_settings = dict(inputs_settings, block_size=pilot["selected"])
            context = fingerprint(conditions)
            cached(plan_path, context, lambda: conditions)
        del cases, references
        stored, reused = cached(path, context, lambda: catalog)
        if reused:
            verify_catalog(stored, catalog)
        catalog = stored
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

        launches = {}

        def comparison_inputs(attempts):
            def on_pair(pair_id, reused):
                committed.add("pairs/" + pair_id.split("/")[1] + ".json")
                progress("direct_comparison", attempts[-1]["candidate_id"], attempts)

            cases, _ = materialize()
            return baseline, launches, cases[0][1], on_pair, measure

        def attempt(folder, item, update, screen=False):
            if "proposal" in item and item["proposal"] is None:
                return rejected_trial(item["id"], folder.relative_to(directory).as_posix(), keep=item["keep"])
            code = candidate_code(item)
            if "source_sha256" in item and hashlib.sha256(code.encode()).hexdigest() != item["source_sha256"]:
                raise ValueError("candidate differs from generated code")
            kernel = engine.symbol(item["id"])
            candidate, code_hash = save_candidate(folder, job, source, code, kernel=kernel)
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
                check, obj = engine.prepare(baseline, candidate, inputs, dict(inputs_settings, case=validation, kernel=kernel), check_id)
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
                    engine.validate_preparation(check, check_id, case=validation, kernel=kernel)
                if reused:
                    verify_check(case, check, inputs_settings)
                    if legacy and check["passed"]:
                        recheck_legacy(candidate, inputs)
                checks[case["name"]] = check
            if all(check["passed"] for check in checks.values()):
                update("benchmarking")
                for case, inputs, digests in cases:
                    binding = pair_binding(context, item["id"], code_hash, case["name"], digests,
                                           checks[case["name"]], inputs_settings, conditions["contract"])

                    if compiled and obj is None:
                        binary = check["execution"].get("binary") if conditions["contract"] >= 11 else None
                        records = engine.restart_records(folder, validation, check_id, kernel=kernel)
                        failure = engine.restart_failure(records, binary)
                        schedule = list(pair_schedule(case["name"], inputs_settings["rounds"]))
                        if not failure and any("candidate" in roles and not (folder / "pairs" / f"{key}.json").exists()
                                               for key, _, roles in schedule):
                            restart = build()
                            record = engine.record_restart(folder, validation, restart, check_id, kernel=kernel)
                            failure = engine.restart_failure([record], binary)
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
                    if kernel and not screen and obj is not None:
                        launches[item["id"]] = obj
            return {"candidate_id": item["id"], "candidate_sha256": code_hash, "filename": job["filename"],
                    "folder": folder.relative_to(directory).as_posix(),
                    "correctness": checks, "measurements": measurements, **engine.evaluate(checks, measurements, conditions, score, failure),
                    **({"discarded_pairs": discarded} if failure else {})}

        result = search(directory, catalog, limits, model, job["goal"], context, journal, attempt, progress,
                        backend=backend, propose_candidate=propose_candidate, proposal_plan=proposal_plan,
                        verify_restored=verify_restored, plan=conditions, source=source, visible=profiles[0],
                        settings_for_pairs=inputs_settings, comparison_inputs=comparison_inputs,
                        started_at=None if resumed else started,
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
            process, _ = cached(process_path, process_id, lambda: deployment.launch(
                directory, job["entry"], inputs_settings, candidate=candidate_path, plan=conditions,
                kernel=engine.symbol(winner["candidate_id"]), digest=winner["candidate_sha256"],
                binaries=engine.expected_binaries(conditions, winner)))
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
                   "costs": search_costs(attempts, result["choices"], result["review"], result.get("intake"),
                                         result.get("agent_decisions", []))}
        if agent:
            summary["reused_turns"] = prior_turns
        if proposal_plan:
            summary["proposal"] = proposal_plan
        if conditions["contract"] >= 14:
            summary["reused_stages"] = prior
        if conditions["contract"] >= 13:
            summary.update(process_scope="after_winner" if winner_committed else "resumed" if resumed else "continuous",
                           reused_sha256=fingerprint(sorted(present)))
            if "pilot" in conditions:
                summary["pilot"] = conditions["pilot"]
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


def run_source(directory, job, source_path, inputs_path, *, measure=measure_entry):
    if job.get("search_version") == 2:
        if job.get("intake"):
            from kernelagent.runtime.intake import prepare

            try:
                job = prepare(directory, job, source_path, inputs_path)
            except (ValueError, MemoryError) as error:
                raise InvalidInput(str(error)) from error
        return run_source_search(directory, job, source_path, inputs_path, measure=measure)
    from kernelagent.agent.legacy import run_legacy

    return run_legacy(directory, job, source_path, inputs_path, measure=measure)
