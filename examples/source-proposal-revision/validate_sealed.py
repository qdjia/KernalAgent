"""Run correctness only on inputs that were outside the source search."""

import json
from argparse import ArgumentParser
from pathlib import Path

import torch

from kernalagent.benchmarking.experiment import load_object
from kernalagent.benchmarking.pair import execution_lock
from kernalagent.evidence.portfolio import sha256
from kernalagent.runtime.inputs import load_entry, materialize_cases, validate_inputs
from kernalagent.runtime.trials import check_candidate
from kernalagent.evidence.verify import verify_source_evidence


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("candidate")
    parser.add_argument("inputs", type=Path)
    args = parser.parse_args()
    proof = verify_source_evidence(args.bundle)
    summary = load_object(args.bundle / "summary.json")
    trial = next(row for row in summary["attempts"] if row["candidate_id"] == args.candidate)
    entry = summary["entry"]
    original = args.bundle / "original.py"
    candidate = args.bundle / trial["folder"] / "candidate.py"
    source = original.read_bytes().decode()
    raw = load_object(args.inputs)
    raw.update({key: summary["inputs"][key] for key in ("rtol", "atol")})
    settings = validate_inputs(raw, source, entry)
    baseline = load_entry(source, original, entry)
    proposed = load_entry(candidate.read_bytes().decode(), candidate, entry)
    with execution_lock(Path.home() / ".kernalagent/gpu-benchmark.lock"), torch.no_grad():
        cases, _ = materialize_cases(settings, raw, include_references=False)
        checks = {case["name"]: {"arguments": case["args"], "input_digests": digests,
                                 **check_candidate(baseline, proposed, inputs, settings)} for case, inputs, digests in cases}
    print(json.dumps({"source_run_id": proof["run_id"], "candidate": args.candidate,
                      "candidate_sha256": trial["candidate_sha256"], "inputs_sha256": sha256(args.inputs),
                      "checks": checks}, indent=2))
    return int(not all(check["passed"] for check in checks.values()))


if __name__ == "__main__":
    raise SystemExit(main())
