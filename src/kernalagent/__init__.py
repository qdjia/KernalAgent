import argparse
import sqlite3
import subprocess
import sys
from pathlib import Path

from .compare import compare
from .experiment import IMPLEMENTATIONS
from .workflow import bench, run_suite, write_report


def main() -> int:
    parser = argparse.ArgumentParser(prog="kernalagent", description="Benchmark GPU inference operators.")
    commands = parser.add_subparsers(dest="command", required=True)

    benchmark = commands.add_parser("bench", help="run an operator experiment on CUDA")
    benchmark.add_argument("config", type=Path, help="experiment configuration JSON")
    benchmark.add_argument("--implementation", required=True, choices=IMPLEMENTATIONS)
    benchmark.add_argument("--output", type=Path, required=True, help="result JSON path")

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

    args = parser.parse_args()
    try:
        match args.command:
            case "bench":
                bench(args.config, args.implementation, args.output)
            case "compare":
                print(compare(args.baseline, args.candidate))
            case "suite":
                run_suite(args.config, args.output_dir)
                print(f"Saved suite report to {args.output_dir / 'report.md'}")
            case "profile":
                from .profiler import collect

                print(f"Saved timeline to {collect(args.config, args.implementation, args.output_dir)}")
            case "import-profile":
                from .profiler import import_profile

                print(f"Saved timeline to {import_profile(args.result, args.trace, args.output)}")
            case "report":
                write_report(args.baseline, args.candidate, args.output, profiles=args.profiles, config=args.config)
                print(f"Saved report to {args.output}")
            case "agent":
                from .agent import run_agent

                path = run_agent(args.request, args.output_dir, args.results, args.profiles, args.image, args.asset_cache)
                print(f"Saved report to {path}")
        return 0
    except (ImportError, OSError, RuntimeError, ValueError, sqlite3.Error, subprocess.CalledProcessError) as error:
        print(f"kernalagent: {error}", file=sys.stderr)
        return 1
