"""Seal a syntax-only first candidate on real SmolLM2 captured inputs."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from kernalagent.agent.model_api import ModelReply
from kernalagent.evidence.portfolio import sha256
from kernalagent.runtime.inputs import measure_entry
from kernalagent.agent.runner import run_source_search
from kernalagent.evidence.archive import export_source_zip


class ScriptedFirstEdit:
    source = "scripted"

    def complete(self, role, settings, prompt, payload):
        cite = next(row["id"] for row in payload["hotspots"] if row["line"] == 7)
        return ModelReply(json.dumps({"start_line": 7, "end_line": 7,
                                      "replacement": "return torch.mul(confidence.square(), scores)",
                                      "hypothesis": "Use an explicit PyTorch multiply.", "fact_ids": [cite]}), {})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = Path(__file__).with_name("gated_logits.py")
    job = {"run_id": uuid4().hex, "entry": "gated_logits", "filename": source.name,
           "mode": "planner", "goal": "Freeze the first candidate for the comparison.", "max_candidates": 1, "budget": 18,
           "source_sha256": sha256(source), "inputs_sha256": sha256(args.inputs),
           "proposal": {"filename": source.name, "strategy": "contextual", "holdouts": ["decode"], "frozen": None}}
    with TemporaryDirectory(prefix="ka-first-") as temp:
        folder = Path(temp)
        run_source_search(folder, job, source, args.inputs, measure=measure_entry, backend=ScriptedFirstEdit())
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(export_source_zip(folder))
        print(job["run_id"])


if __name__ == "__main__":
    main()
