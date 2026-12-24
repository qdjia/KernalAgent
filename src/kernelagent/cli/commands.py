import json
import os
import sqlite3
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path
from uuid import uuid4
from kernelagent.agent.model_api import model_settings
from kernelagent.benchmarking.compare import compare
from kernelagent.benchmarking.experiment import save_result
from kernelagent.benchmarking.workflow import bench, write_report
from kernelagent.cli.arguments import SOURCE_CAPTURES, parser


def settings_from(args, mode):
    return model_settings(mode, args.base_url, args.planner_model, args.reviewer_model,
                          args.model_timeout, args.max_planner_calls, args.max_reviewer_calls,
                          args.max_model_tokens, args.reasoning_effort, args.json_schema)


def main() -> int:
    cli = parser()
    args = cli.parse_args()
    try:
        match args.command:
            case "artifacts":
                from kernelagent.evidence.artifacts import inventory, linked, prune, recover_archive

                root = args.root.absolute()
                if not root.is_dir() or any(linked(p) for p in (root, *root.parents)):
                    raise ValueError("expected a local directory without links or junctions")
                if args.action != "inspect" and not root.resolve().is_relative_to(Path("results").resolve()):
                    raise ValueError("artifact changes require a workbench inside results")
                if args.action == "recover":
                    result = recover_archive(root, args.run_id)
                else:
                    result = inventory(root) if args.action == "inspect" else prune(root, apply=args.apply)
                print(json.dumps(result, indent=2))
            case "bench":
                bench(args.config, args.implementation, args.output, block_size=args.block_size)
            case "compare":
                print(compare(args.baseline, args.candidate))
            case "profile":
                from kernelagent.benchmarking.profiler import collect

                path = collect(args.config, args.implementation, args.output_dir, block_size=args.block_size)
                print(f"Saved timeline to {path}")
            case "import-profile":
                from kernelagent.benchmarking.profiler import import_profile

                print(f"Saved timeline to {import_profile(args.result, args.trace, args.output)}")
            case "report":
                write_report(args.baseline, args.candidate, args.output, profiles=args.profiles, config=args.config)
                print(f"Saved report to {args.output}")
            case "experiment":
                from kernelagent.benchmarking.rounds import load_plan, resume_experiment, run_experiment

                overrides = dict(baseline=args.baseline, candidate=args.candidate, also_compare=args.also_compare, profile=args.profile)
                if args.resume:
                    if args.plan is not None or any(value is not None for value in overrides.values()):
                        cli.error("--resume uses the saved plan and does not accept a plan argument or overrides")
                    path = resume_experiment(args.resume)
                else:
                    if args.plan is None:
                        cli.error("a plan is required with --output-dir")
                    path = run_experiment(load_plan(args.plan, **overrides), args.plan.parent, args.output_dir)
                print(f"Saved report to {path}")
            case "pair":
                from kernelagent.benchmarking.pair import PairSpec, measure_pair

                with redirect_stdout(sys.stderr):
                    result = measure_pair(PairSpec.from_file(args.spec), args.run_dir)
                print(json.dumps(result, default=str, allow_nan=False))
            case "task":
                try:
                    from kernelagent.agent.task import TaskRunner
                except ModuleNotFoundError as error:
                    if (error.name or "").startswith("langgraph"):
                        raise RuntimeError("task requires the graph extra. Use `uv run --extra graph`.") from error
                    raise

                runner = TaskRunner(args.root)
                with redirect_stdout(sys.stderr):
                    if args.task_command == "start":
                        run_id = args.run_id or uuid4().hex
                        print(f"Task run_id: {run_id}", flush=True)
                        settings = settings_from(args, args.mode)
                        status = runner.start(args.plan, args.goal, args.budget, run_id=run_id, settings=settings)
                    elif args.task_command == "resume":
                        status = runner.resume(args.run_id)
                    else:
                        status = runner.status(args.run_id)
                print(json.dumps(status, ensure_ascii=True, indent=2, allow_nan=False))
            case "evaluate":
                from kernelagent.studies.evaluation import evaluate_modes, frozen_cases

                path = (frozen_cases(args.output_dir, args.frozen, settings_from(args, "adaptive")) if args.frozen
                        else evaluate_modes(args.output_dir))
                print(f"Saved evaluation to {path}")
            case "attention":
                if args.attention_command == "capture":
                    from kernelagent.capture.attention_capture import REVISION, capture

                    result = capture(args.model_dir, args.output_dir, args.revision or REVISION, layer=args.layer,
                                     tokens=args.tokens, padding=args.left_padding, dtype=args.dtype)
                    print(json.dumps(result, ensure_ascii=True, indent=2))
                else:
                    from kernelagent.capture.attention import make_plan

                    path = make_plan(args.capture_dir, args.output, args.prefill_candidate, args.decode_candidate)
                    print(f"Saved plan to {path}")
            case "evidence":
                from kernelagent.evidence.portfolio import pack_evidence, verify_evidence

                if args.evidence_command == "pack":
                    print(f"Saved evidence to {pack_evidence(args.run_dir, args.output_dir)}")
                else:
                    result = verify_evidence(args.bundle, args.output)
                    print(json.dumps(result, ensure_ascii=True, indent=2, allow_nan=False))
            case "workbench":
                from importlib.util import find_spec

                if find_spec("streamlit") is None:
                    raise RuntimeError("workbench requires the ui extra. Use `uv run --extra ui`.")
                if not 1 <= args.port <= 65535:
                    raise ValueError("workbench port must be between 1 and 65535")
                app = Path(__file__).resolve().parents[1] / "workbench/app.py"
                env = {**os.environ, "KERNELAGENT_WORKBENCH_ROOT": str(args.root.resolve())}
                return subprocess.run([sys.executable, "-m", "streamlit", "run", str(app),
                                       "--server.address=127.0.0.1", f"--server.port={args.port}",
                                       "--server.headless=true", "--server.fileWatcherType=none", "--browser.gatherUsageStats=false",
                                       "--theme.base=light", "--theme.primaryColor=#176a80",
                                       "--theme.secondaryBackgroundColor=#edf4f6"], env=env).returncode
            case "optimize":
                from kernelagent.workbench.service import Workbench

                if args.optimize_command == "preview":
                    from kernelagent.analysis.inference import preview_inputs

                    payload = preview_inputs(args.source.read_bytes().decode("utf-8-sig"),args.entry,args.constraints)
                elif args.optimize_command == "graph":
                    from io import BytesIO
                    from kernelagent.benchmarking.experiment import load_object
                    from kernelagent.analysis.graph_report import graph_lines, graph_report
                    from kernelagent.evidence.verify import open_source_evidence
                    from kernelagent.evidence.archive import export_source_zip

                    archive = Path(args.run_or_zip)
                    if not archive.is_file():
                        archive = BytesIO(export_source_zip(Workbench(args.root).run_dir(args.run_or_zip)))
                    with open_source_evidence(archive) as (bundle, proof):
                        summary = load_object(bundle / "summary.json")
                        if not summary["selection"].get("analysis"):
                            raise ValueError("this archive predates graph capture, start a new source run")
                        scenes = graph_report(summary, load_object(bundle / "profile.json")["result"])
                    if not args.json:
                        print("\n".join(graph_lines(scenes)))
                        return 0
                    payload = {"run_id": proof["run_id"], "scenarios": scenes}
                elif args.optimize_command in ("probe", "rebuild"):
                    from kernelagent.runtime.deployment import isolated
                    from kernelagent.benchmarking.pair import execution_lock

                    probe = args.optimize_command == "probe"
                    try:
                        with execution_lock(Path.home() / ".kernelagent/gpu-benchmark.lock"):
                            payload = isolated(args.optimize_command, {} if probe else {"archive": str(args.archive.resolve())})
                    except (RuntimeError, OSError) as error:
                        payload = {"failure": "gpu_busy" if isinstance(error.__cause__, OSError) else "worker_start"}
                    if probe and "failure" in payload:
                        payload = {"check": {"passed": False, "kind": payload["failure"]}}
                elif args.optimize_command == "verify":
                    from kernelagent.evidence.verify import open_source_evidence

                    with open_source_evidence(args.bundle) as (_, payload):
                        pass
                elif args.optimize_command == "summarize":
                    from kernelagent.studies.calibration import summarize_runs

                    payload = summarize_runs(args.bundles)
                elif args.optimize_command == "profile-timing":
                    from kernelagent.studies.calibration import profile_timing

                    payload = profile_timing(args.bundle, args.output_dir, candidate=args.candidate,
                                             diagnostic_sides=args.diagnostic_sides, profile_blocks=args.profile_blocks)
                elif args.optimize_command in ("timing-study", "revision-study"):
                    from kernelagent.benchmarking.pair import execution_lock
                    from kernelagent.studies.revision_study import run_revision_study
                    from kernelagent.studies.timing_study import run_study

                    study = run_study if args.optimize_command == "timing-study" else run_revision_study
                    with execution_lock(args.output_dir / "study.lock"):
                        payload = study(args.specification, args.output_dir)
                elif args.optimize_command == "timing-summary":
                    from kernelagent.studies.timing_study import summarize_study

                    payload = summarize_study(args.directory)
                elif args.optimize_command == "revision-summary":
                    from kernelagent.studies.revision_study import summarize_revision_study

                    payload = summarize_revision_study(args.directory)
                elif args.optimize_command == "execution-diff":
                    from kernelagent.studies.calibration import trace_bundle

                    payload = trace_bundle(args.bundle, args.candidate)
                elif args.optimize_command in SOURCE_CAPTURES:
                    from kernelagent.capture.capture import capture_smol_source

                    payload = capture_smol_source(args.model_dir, args.output_dir, operator=args.optimize_command,
                                                  layer=args.layer, tokens=args.tokens, padding=args.left_padding)
                elif args.optimize_command == "evaluate":
                    from kernelagent.studies.source_evaluation import evaluate_source

                    payload = evaluate_source(args.bundle, live_models=args.live_models)
                elif args.optimize_command in ("proposal-batch", "proposal-summary"):
                    from kernelagent.studies.generalization import run_suite, summarize_suite

                    payload = (run_suite(args.suite, args.output_dir, strategy=args.proposal_strategy) if args.optimize_command == "proposal-batch"
                               else summarize_suite(args.directory))
                else:
                    service = Workbench(args.root)
                    if args.optimize_command == "start":
                        run_id = args.run_id or uuid4().hex
                        service.submit_source(run_id, args.source.name, args.source.read_bytes().decode("utf-8-sig"),
                                              args.inputs.read_bytes().decode("utf-8-sig") if args.inputs else None, args.entry, args.goal, args.mode,
                                              constraints=args.constraints, probes=args.probes, assist=args.assist_inputs, seed=args.seed,
                                              backend=args.backend, expected_calls=args.expected_calls, compile_budget=args.compile_budget,
                                              kernel_search=args.kernel_search, calibrate=args.calibrate, agent=args.agent,
                                              generation=args.generation, search=args.search, max_candidates=args.max_candidates, pair_budget=args.pair_budget, model_proposal=args.model_proposal,
                                              holdouts=args.holdout, proposal_from=args.proposal_from, proposal_strategy=args.proposal_strategy,
                                              execution_feedback=args.execution_feedback)
                    else:
                        run_id = args.run_id
                        if service.read_job(run_id).get("kind") != "source":
                            raise ValueError("run_id does not refer to a source optimization")
                        if args.optimize_command == "resume":
                            service.resume(run_id)
                    payload = service.status(run_id)
                    if args.optimize_command == "status" and args.export:
                        from kernelagent.evidence.archive import export_source_zip

                        if payload["status"] != "finished":
                            raise ValueError("export requires a completed source run")
                        archive = export_source_zip(service.run_dir(run_id))
                        with args.export.open("xb") as output:
                            output.write(archive)
                        payload["export"] = str(args.export)
                if getattr(args, "output", None):
                    save_result(args.output, payload)
                print(json.dumps(payload, ensure_ascii=True, indent=2, allow_nan=False))
                if payload.get("job", {}).get("worker") == "invalid_evidence":
                    return 1
                if args.optimize_command == "probe" and not payload["check"]["passed"]:
                    return 1
                if args.optimize_command == "rebuild" and "failure" in payload:
                    return 1
        return 0
    except (ImportError, OSError, RuntimeError, ValueError, SyntaxError, MemoryError, sqlite3.Error, subprocess.CalledProcessError) as error:
        print(f"kernelagent: {error}", file=sys.stderr)
        return 1
