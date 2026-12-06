import argparse
import json
import sqlite3
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path
from uuid import uuid4

from .attention_input import BACKENDS
from .compare import compare
from .experiment import IMPLEMENTATIONS
from .model_api import MODES, model_settings
from .workflow import bench, run_suite, write_report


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

    suite = commands.add_parser("suite", help="run and report a batch of operator cases")
    suite.add_argument("config", type=Path)
    suite.add_argument("--output-dir", type=Path, required=True)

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

    agent = commands.add_parser("agent", help="run or analyze a benchmark from a natural language request")
    agent.add_argument("request")
    agent.add_argument("--output-dir", type=Path)
    agent.add_argument("--results", type=Path, nargs=2, metavar=("BASELINE", "CANDIDATE"))
    agent.add_argument("--profiles", type=Path, nargs=2, metavar=("BASELINE", "CANDIDATE"))
    agent.add_argument("--image", type=Path)
    agent.add_argument("--asset-cache", type=Path, default=Path("results/model-assets"))
    agent.add_argument("--baseline", choices=IMPLEMENTATIONS)
    agent.add_argument("--candidate", choices=IMPLEMENTATIONS)
    agent.add_argument("--profile", action=argparse.BooleanOptionalAction, default=None)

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

    args = parser.parse_args()
    try:
        match args.command:
            case "bench":
                bench(args.config, args.implementation, args.output, block_size=args.block_size)
            case "compare":
                print(compare(args.baseline, args.candidate))
            case "suite":
                run_suite(args.config, args.output_dir)
                print(f"Saved suite report to {args.output_dir / 'report.md'}")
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
            case "agent":
                from .agent import run_agent

                path = run_agent(
                    args.request, args.output_dir, args.results, args.profiles, args.image, args.asset_cache,
                    baseline=args.baseline, candidate=args.candidate, profile=args.profile,
                )
                print(f"Saved report to {path}")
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
        return 0
    except (ImportError, OSError, RuntimeError, ValueError, sqlite3.Error, subprocess.CalledProcessError) as error:
        print(f"kernalagent: {error}", file=sys.stderr)
        return 1
