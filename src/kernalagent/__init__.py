import argparse
import json
import os
import sqlite3
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path
from uuid import uuid4

from .attention_input import BACKENDS
from .compare import compare
from .experiment import IMPLEMENTATIONS, save_result
from .model_api import MODES, model_settings
from .workflow import bench, write_report


def add_model_options(parser):
    parser.add_argument("--base-url")
    parser.add_argument("--planner-model")
    parser.add_argument("--reviewer-model")
    parser.add_argument("--model-timeout", type=float, default=20)
    parser.add_argument("--max-planner-calls", type=int, default=4)
    parser.add_argument("--max-reviewer-calls", type=int, default=4)
    parser.add_argument("--max-model-tokens", type=int, default=512)
    parser.add_argument("--reasoning-effort", help="optional reasoning effort for a compatible API")
    parser.add_argument("--json-schema", action="store_true", help="request constrained JSON from a compatible API")


def settings_from(args, mode):
    return model_settings(mode, args.base_url, args.planner_model, args.reviewer_model,
                          args.model_timeout, args.max_planner_calls, args.max_reviewer_calls,
                          args.max_model_tokens, args.reasoning_effort, args.json_schema)


def main() -> int:
    parser = argparse.ArgumentParser(prog="kernalagent", description="Benchmark GPU inference operators.")
    commands = parser.add_subparsers(dest="command", required=True)

    benchmark = commands.add_parser("bench", help="run an operator experiment on CUDA")
    benchmark.add_argument("config", type=Path, help="experiment configuration JSON")
    benchmark.add_argument("--implementation", required=True, choices=IMPLEMENTATIONS)
    benchmark.add_argument("--output", type=Path, required=True, help="result JSON path")
    benchmark.add_argument("--block-size", type=int, default=1, help="CUDA calls per timing sample")

    comparison = commands.add_parser("compare", help="compare two result files offline")
    comparison.add_argument("baseline", type=Path)
    comparison.add_argument("candidate", type=Path)

    profile = commands.add_parser("profile", help="collect a CUDA/NVTX trace with Nsight Systems")
    profile.add_argument("config", type=Path)
    profile.add_argument("--implementation", required=True, choices=IMPLEMENTATIONS)
    profile.add_argument("--output-dir", type=Path, required=True)
    profile.add_argument("--block-size", type=int, default=1)

    importer = commands.add_parser("import-profile", help="link an existing Nsight trace to a result")
    importer.add_argument("result", type=Path)
    importer.add_argument("trace", type=Path)
    importer.add_argument("--output", type=Path, required=True)

    report = commands.add_parser("report", help="write a Markdown report from two results")
    report.add_argument("baseline", type=Path)
    report.add_argument("candidate", type=Path)
    report.add_argument("--profiles", type=Path, nargs=2, metavar=("BASELINE", "CANDIDATE"))
    report.add_argument("--config", type=Path)
    report.add_argument("--output", type=Path, required=True)

    experiment = commands.add_parser("experiment", help="run interleaved A/A and A/B operator measurements")
    experiment.add_argument("plan", type=Path, nargs="?")
    target = experiment.add_mutually_exclusive_group(required=True)
    target.add_argument("--output-dir", type=Path)
    target.add_argument("--resume", type=Path, metavar="RUN_DIR", help="continue from RUN_DIR/plan.json")
    experiment.add_argument("--baseline", choices=IMPLEMENTATIONS)
    experiment.add_argument("--candidate", choices=IMPLEMENTATIONS)
    experiment.add_argument("--also-compare", choices=IMPLEMENTATIONS, action="append")
    experiment.add_argument("--profile", action=argparse.BooleanOptionalAction, default=None)

    pair = commands.add_parser("pair", help="execute or recover one pair from an explicit JSON spec")
    pair.add_argument("spec", type=Path)
    pair.add_argument("--run-dir", type=Path, required=True)

    task = commands.add_parser("task", help="start, inspect or resume a checkpointed operator task")
    task_actions = task.add_subparsers(dest="task_command", required=True)
    start = task_actions.add_parser("start")
    start.add_argument("plan", type=Path)
    start.add_argument("--goal", required=True)
    start.add_argument("--budget", type=int, required=True, help="total pair budget including the initial plan")
    start.add_argument("--run-id", help="optional known ID (32 lowercase hexadecimal characters)")
    start.add_argument("--mode", choices=MODES, default="rules")
    add_model_options(start)
    for name in ("status", "resume"):
        task_actions.add_parser(name).add_argument("run_id")
    for action in task_actions.choices.values():
        action.add_argument("--root", type=Path, default=Path("results/tasks"))

    evaluation = commands.add_parser("evaluate", help="compare four decision modes on identical evidence")
    evaluation.add_argument("--output-dir", type=Path, required=True)
    evaluation.add_argument("--frozen", type=Path, metavar="RUN_DIR", help="call real models on saved CUDA evidence")
    add_model_options(evaluation)

    attention = commands.add_parser("attention", help="capture and probe decoder attention calls")
    attention_actions = attention.add_subparsers(dest="attention_command", required=True)
    capture = attention_actions.add_parser("capture")
    capture.add_argument("model_dir", type=Path)
    capture.add_argument("--output-dir", type=Path, required=True)
    capture.add_argument("--revision", default=None, help="ModelScope revision of the local model and tokenizer")
    capture.add_argument("--layer", type=int, default=6)
    capture.add_argument("--tokens", type=int, default=264)
    capture.add_argument("--left-padding", type=int, default=8)
    capture.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    attention_plan = attention_actions.add_parser("plan")
    attention_plan.add_argument("capture_dir", type=Path)
    attention_plan.add_argument("--output", type=Path, required=True)
    for stage in ("prefill", "decode"):
        attention_plan.add_argument(f"--{stage}-candidate", choices=("auto", *BACKENDS), default="auto")

    evidence = commands.add_parser("evidence", help="package or verify a portable benchmark evidence directory")
    evidence_actions = evidence.add_subparsers(dest="evidence_command", required=True)
    pack = evidence_actions.add_parser("pack")
    pack.add_argument("run_dir", type=Path)
    pack.add_argument("--output-dir", type=Path, required=True)
    verify = evidence_actions.add_parser("verify")
    verify.add_argument("bundle", type=Path)
    verify.add_argument("--output", type=Path, help="optional recomputed comparison JSON")

    workbench = commands.add_parser("workbench", help="launch the local Streamlit workbench")
    workbench.add_argument("--port", type=int, default=8501)
    workbench.add_argument("--root", type=Path, default=Path("results/w"), help="directory for workbench runs")

    from .source_proposals import STRATEGIES

    optimize = commands.add_parser("optimize", help="profile and optimize a trusted PyTorch source file")
    source_commands = optimize.add_subparsers(dest="optimize_command", required=True)
    source_start = source_commands.add_parser("start")
    source_commands.add_parser("probe", help="run one isolated CUDA Inductor capability check")
    rebuild = source_commands.add_parser("rebuild", help="execute and check a TRUSTED compiled recommendation")
    rebuild.add_argument("archive", type=Path)
    source_start.add_argument("--backend", choices=("eager", "auto", "inductor"), default="eager")
    source_start.add_argument("--expected-calls", type=int, help="invocations per input specialization")
    source_start.add_argument("--compile-budget", type=int, default=1, help="maximum compiled plans")
    source_start.add_argument("source", type=Path)
    source_start.add_argument("--entry")
    source_start.add_argument("--constraints", type=json.loads, help="JSON mapping of parameter names to shape, dtype or scalar")
    source_start.add_argument("--probes", type=int, default=3)
    source_start.add_argument("--seed", type=int, default=71)
    source_start.add_argument("--assist-inputs", action="store_true", help="authorize at most one input suggestion with source and goal; search mode is unchanged")
    source_start.add_argument("--inputs", type=Path)
    source_start.add_argument("--goal", default="Improve whole-function latency while preserving outputs")
    source_start.add_argument("--mode", choices=MODES)
    source_start.add_argument("--search", choices=("static", "staged", "feedback"), default="static",
                              help="static 3A, staged visible-first control, or adaptive visible feedback")
    source_start.add_argument("--generation", choices=("graph", "rules", "local"), default="graph",
                              help="graph combines existing rules and generated edits; model access is separate")
    source_start.add_argument("--max-candidates", type=int, default=2)
    source_start.add_argument("--pair-budget", type=int, help="defaults to a full comparison for each allowed attempt")
    source_start.add_argument("--run-id")
    proposal_options = source_start.add_mutually_exclusive_group()
    proposal_options.add_argument("--model-proposal", action="store_true", help="request a local PyTorch patch from the configured planner")
    proposal_options.add_argument("--proposal-from", type=Path, help="repeat a winning proposal from an unpacked verified bundle without an API call")
    source_start.add_argument("--proposal-strategy", choices=STRATEGIES, default="contextual")
    source_start.add_argument("--execution-feedback", action="store_true", help="trace one inconclusive visible patch before another turn")
    source_start.add_argument("--holdout", action="append", default=[], help="scenario excluded from model prompts; repeat for multiple scenarios")
    preview = source_commands.add_parser("preview", help="static preview without running user code")
    preview.add_argument("source", type=Path)
    preview.add_argument("--entry")
    preview.add_argument("--constraints", type=json.loads, default={})
    graph = source_commands.add_parser("graph", help="read verified eager graph opportunities from a run ID or ZIP")
    graph.add_argument("run_or_zip")
    graph.add_argument("--json", action="store_true", help="include dataflow, costs, references and trial status")
    status = source_commands.add_parser("status")
    status.add_argument("run_id")
    status.add_argument("--export", type=Path, help="write a verified evidence ZIP including experimental trials")
    source_commands.add_parser("resume").add_argument("run_id")
    for command in source_commands.choices.values():
        command.add_argument("--root", type=Path, default=Path("results/w"))
    source_verify = source_commands.add_parser("verify")
    source_verify.add_argument("bundle", type=Path)
    source_captures = {"capture-rmsnorm": 264, "capture-eager-attention": 128, "capture-rope-query": 64}
    for command, tokens in source_captures.items():
        source_capture = source_commands.add_parser(command, help="capture official operator inputs during pinned SmolLM2 generation")
        source_capture.add_argument("model_dir", type=Path)
        source_capture.add_argument("--output-dir", type=Path, required=True)
        source_capture.add_argument("--layer", type=int, default=6)
        source_capture.add_argument("--tokens", type=int, default=tokens)
        source_capture.add_argument("--left-padding", type=int, default=8)
    source_evaluate = source_commands.add_parser("evaluate", help="replay source strategies against a verified multi-candidate evidence directory")
    source_evaluate.add_argument("bundle", type=Path)
    source_evaluate.add_argument("--output", type=Path)
    source_evaluate.add_argument("--live-models", action="store_true", help="use the configured APIs instead of scripted decisions")
    source_batch = source_commands.add_parser("proposal-batch", help="run rules and a single live proposal per frozen source case")
    source_batch.add_argument("suite", type=Path)
    source_batch.add_argument("--output-dir", type=Path, required=True)
    source_batch.add_argument("--proposal-strategy", choices=STRATEGIES, default="contextual")
    source_batch_summary = source_commands.add_parser("proposal-summary", help="recompute batch results from verified ZIP evidence")
    source_batch_summary.add_argument("directory", type=Path)
    source_summarize = source_commands.add_parser("summarize", help="compare independent, matching source evidence bundles")
    source_summarize.add_argument("bundles", type=Path, nargs="+")
    source_summarize.add_argument("--output", type=Path)
    source_timing = source_commands.add_parser("profile-timing", help="inspect CUDA kernels and synchronized wall time separately")
    source_timing.add_argument("bundle", type=Path)
    source_timing.add_argument("--output-dir", type=Path, required=True)
    source_timing.add_argument("--candidate", help="select an already measured candidate from a multi-attempt bundle")
    source_timing.add_argument("--diagnostic-sides", type=int, default=2)
    source_timing.add_argument("--profile-blocks", type=int, default=1)
    timing_study = source_commands.add_parser("timing-study", help="compare the original and a calibrated frozen CUDA protocol")
    timing_study.add_argument("specification", type=Path)
    timing_study.add_argument("--output-dir", type=Path, required=True)
    timing_summary = source_commands.add_parser("timing-summary", help="recompute a timing study from its portable evidence")
    timing_summary.add_argument("directory", type=Path)
    execution_diff = source_commands.add_parser("execution-diff", help="trace a measured candidate on visible inputs only")
    execution_diff.add_argument("bundle", type=Path)
    execution_diff.add_argument("--candidate", required=True)
    execution_diff.add_argument("--output", type=Path, required=True)
    revision_study = source_commands.add_parser("revision-study", help="compare one real revision with and without visible traces")
    revision_study.add_argument("specification", type=Path)
    revision_study.add_argument("--output-dir", type=Path, required=True)
    revision_summary = source_commands.add_parser("revision-summary", help="recompute a revision study from source evidence")
    revision_summary.add_argument("directory", type=Path)

    args = parser.parse_args()
    try:
        match args.command:
            case "bench":
                bench(args.config, args.implementation, args.output, block_size=args.block_size)
            case "compare":
                print(compare(args.baseline, args.candidate))
            case "profile":
                from .profiler import collect

                path = collect(args.config, args.implementation, args.output_dir, block_size=args.block_size)
                print(f"Saved timeline to {path}")
            case "import-profile":
                from .profiler import import_profile

                print(f"Saved timeline to {import_profile(args.result, args.trace, args.output)}")
            case "report":
                write_report(args.baseline, args.candidate, args.output, profiles=args.profiles, config=args.config)
                print(f"Saved report to {args.output}")
            case "experiment":
                from .rounds import load_plan, resume_experiment, run_experiment

                overrides = dict(baseline=args.baseline, candidate=args.candidate, also_compare=args.also_compare, profile=args.profile)
                if args.resume:
                    if args.plan is not None or any(value is not None for value in overrides.values()):
                        experiment.error("--resume uses the saved plan and does not accept a plan argument or overrides")
                    path = resume_experiment(args.resume)
                else:
                    if args.plan is None:
                        experiment.error("a plan is required with --output-dir")
                    path = run_experiment(load_plan(args.plan, **overrides), args.plan.parent, args.output_dir)
                print(f"Saved report to {path}")
            case "pair":
                from .pair import PairSpec, measure_pair

                with redirect_stdout(sys.stderr):
                    result = measure_pair(PairSpec.from_file(args.spec), args.run_dir)
                print(json.dumps(result, default=str, allow_nan=False))
            case "task":
                try:
                    from .task import TaskRunner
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
                from .evaluation import evaluate_modes, frozen_cases

                path = (frozen_cases(args.output_dir, args.frozen, settings_from(args, "adaptive")) if args.frozen
                        else evaluate_modes(args.output_dir))
                print(f"Saved evaluation to {path}")
            case "attention":
                if args.attention_command == "capture":
                    from .attention_capture import REVISION, capture

                    result = capture(args.model_dir, args.output_dir, args.revision or REVISION, layer=args.layer,
                                     tokens=args.tokens, padding=args.left_padding, dtype=args.dtype)
                    print(json.dumps(result, ensure_ascii=True, indent=2))
                else:
                    from .attention import make_plan

                    path = make_plan(args.capture_dir, args.output, args.prefill_candidate, args.decode_candidate)
                    print(f"Saved plan to {path}")
            case "evidence":
                from .portfolio import pack_evidence, verify_evidence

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
                app = Path(__file__).with_name("workbench_app.py")
                env = {**os.environ, "KERNALAGENT_WORKBENCH_ROOT": str(args.root.resolve())}
                return subprocess.run([sys.executable, "-m", "streamlit", "run", str(app),
                                       "--server.address=127.0.0.1", f"--server.port={args.port}",
                                       "--server.headless=true", "--server.fileWatcherType=none", "--browser.gatherUsageStats=false",
                                       "--theme.base=light", "--theme.primaryColor=#176a80",
                                       "--theme.secondaryBackgroundColor=#edf4f6"], env=env).returncode
            case "optimize":
                from .workbench import Workbench

                if args.optimize_command == "preview":
                    from .source_inference import preview_inputs

                    payload = preview_inputs(args.source.read_bytes().decode("utf-8-sig"),args.entry,args.constraints)
                elif args.optimize_command == "graph":
                    from io import BytesIO
                    from .experiment import load_object
                    from .source_graph_report import graph_lines, graph_report
                    from .source_task import open_source_evidence
                    from .workbench import export_source_zip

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
                    from .source_deployment import isolated
                    from .pair import execution_lock

                    probe = args.optimize_command == "probe"
                    try:
                        with execution_lock(Path.home() / ".kernalagent/gpu-benchmark.lock"):
                            payload = isolated(args.optimize_command, {} if probe else {"archive": str(args.archive.resolve())})
                    except (RuntimeError, OSError) as error:
                        payload = {"failure": "gpu_busy" if isinstance(error.__cause__, OSError) else "worker_start"}
                    if probe and "failure" in payload:
                        payload = {"check": {"passed": False, "kind": payload["failure"], **payload}}
                elif args.optimize_command == "verify":
                    from .source_task import open_source_evidence, verify_source_evidence

                    if args.bundle.is_file():
                        with open_source_evidence(args.bundle) as (_, proof):
                            payload = proof
                    else:
                        payload = verify_source_evidence(args.bundle)
                elif args.optimize_command == "summarize":
                    from .source_calibration import summarize_runs

                    payload = summarize_runs(args.bundles)
                elif args.optimize_command == "profile-timing":
                    from .source_calibration import profile_timing

                    payload = profile_timing(args.bundle, args.output_dir, candidate=args.candidate,
                                             diagnostic_sides=args.diagnostic_sides, profile_blocks=args.profile_blocks)
                elif args.optimize_command in ("timing-study", "revision-study"):
                    from .pair import execution_lock
                    from .source_revision_study import run_revision_study
                    from .source_timing_study import run_study

                    study = run_study if args.optimize_command == "timing-study" else run_revision_study
                    with execution_lock(args.output_dir / "study.lock"):
                        payload = study(args.specification, args.output_dir)
                elif args.optimize_command == "timing-summary":
                    from .source_timing_study import summarize_study

                    payload = summarize_study(args.directory)
                elif args.optimize_command == "revision-summary":
                    from .source_revision_study import summarize_revision_study

                    payload = summarize_revision_study(args.directory)
                elif args.optimize_command == "execution-diff":
                    from .source_execution import trace_bundle

                    payload = trace_bundle(args.bundle, args.candidate)
                elif args.optimize_command in source_captures:
                    from .source_capture import capture_smol_source

                    payload = capture_smol_source(args.model_dir, args.output_dir, operator=args.optimize_command,
                                                  layer=args.layer, tokens=args.tokens, padding=args.left_padding)
                elif args.optimize_command == "evaluate":
                    from .source_evaluation import evaluate_source

                    payload = evaluate_source(args.bundle, live_models=args.live_models)
                elif args.optimize_command in ("proposal-batch", "proposal-summary"):
                    from .source_generalization import run_suite, summarize_suite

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
                        from .workbench import export_source_zip

                        if payload["status"] != "finished":
                            raise ValueError("export requires a completed source run")
                        archive = export_source_zip(service.run_dir(run_id))
                        with args.export.open("xb") as output:
                            output.write(archive)
                        payload["export"] = str(args.export)
                if getattr(args, "output", None):
                    save_result(args.output, payload)
                print(json.dumps(payload, ensure_ascii=True, indent=2, allow_nan=False))
                if args.optimize_command == "probe" and not payload["check"]["passed"]:
                    return 1
                if args.optimize_command == "rebuild" and "failure" in payload:
                    return 1
        return 0
    except (ImportError, OSError, RuntimeError, ValueError, SyntaxError, MemoryError, sqlite3.Error, subprocess.CalledProcessError) as error:
        print(f"kernalagent: {error}", file=sys.stderr)
        return 1
