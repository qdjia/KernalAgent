import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from kernalagent.decision import CallJournal
from kernalagent.model_api import ModelReply, model_settings
from kernalagent.portfolio import sha256
from kernalagent.source_execution import execution_signature
from kernalagent.source_proposals import propose, visible_evidence
from kernalagent.source_search import run_source_search

try:
    import torch
except ImportError:
    torch = None

ARCHIVE = Path(__file__).resolve().parents[1] / "portfolio" / "source-proposal-revision" / "normalized_blend" / "evidence.zip"


class SourceExecutionTests(unittest.TestCase):
    def test_division_overload_is_not_a_new_execution_sequence(self):
        row = {"sequence": [{"operator": "aten.div.Tensor", "distinct_outputs": []}], "dispatch_count": 3,
               "kernel_count": 3, "kernel_names": ["division"] * 3, "device_copy_or_set_events": 0}
        other = {**row, "sequence": [{"operator": "aten.div.Tensor_mode", "distinct_outputs": []}]}
        self.assertEqual(execution_signature(row), execution_signature(other))
        self.assertNotEqual(execution_signature(row), execution_signature({**other, "kernel_names": ["different"] * 3}))

    def test_revision_can_keep_original_with_only_visible_execution_citations(self):
        with ZipFile(ARCHIVE) as archive:
            summary = json.loads(archive.read("summary.json"))
            profiles = json.loads(archive.read("profile.json"))["result"]
            source = archive.read("original.py").decode()
        old = summary["proposal"]
        plan = {**old, "revision_seed": {"execution_feedback": True}}
        facts, layouts = visible_evidence(profiles, summary["inputs"], old["holdouts"])
        trace = {"repeats": 3, "dispatch_count": 15, "kernel_count": 15, "kernel_cuda_us": 10,
                 "device_copy_or_set_events": 0, "sequence": []}
        execution = {"scope": "trace only", "scenarios": {"visible": {"baseline": trace, "candidate": trace}}}
        citation = "execution/visible/candidate/totals"
        requests = []

        class Backend:
            source = "scripted"

            def complete(self, role, settings, prompt, payload):
                requests.append(payload)
                return ModelReply(json.dumps({"keep_original": "Kernel count unchanged.", "fact_ids": [next(iter(facts))],
                                              "execution_fact_ids": [citation]}), {})

        with tempfile.TemporaryDirectory() as temp:
            journal = CallJournal(Path(temp) / "audit.sqlite3", "revision")
            action = propose(source, summary["entry"], "preserve the result", summary["attempts"][:1], summary["choices"][:1],
                             "proposal-2", plan, facts, layouts, journal, model_settings("planner", planner_calls=1),
                             2, Backend(), execution=execution)
        payload, = requests
        self.assertNotIn("held_out", json.dumps(payload))
        self.assertEqual(payload["visible_execution"]["facts"][citation]["kernel_count"], 15)
        self.assertEqual(action["keep_original"], "Kernel count unchanged.")
        self.assertIsNone(action["proposal"])

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA required")
    def test_live_opt_in_traces_once_after_an_inconclusive_candidate(self):
        requests = []
        with ZipFile(ARCHIVE) as archive, tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            source, inputs = folder / "original.py", folder / "input-spec.json"
            source.write_bytes(archive.read("original.py"))
            inputs.write_bytes(archive.read("input-spec.json"))
            published = json.loads(archive.read("summary.json"))

            class Backend:
                source = "scripted"

                def complete(self, role, settings, prompt, payload):
                    requests.append(payload)
                    if len(requests) == 1:
                        reply = {**published["choices"][0]["proposal"], "fact_ids": [payload["hotspots"][0]["id"]]}
                    else:
                        reply = {"keep_original": "Neither timing nor the trace supports another edit.",
                                 "fact_ids": [payload["hotspots"][0]["id"]],
                                 "execution_fact_ids": ["execution/visible/candidate/totals"]}
                    return ModelReply(json.dumps(reply), {})

            job = {"run_id": "live-test", "entry": published["entry"], "mode": "planner", "goal": "preserve output",
                   "filename": published["proposal"]["filename"], "source_sha256": sha256(source), "inputs_sha256": sha256(inputs),
                   "budget": 36, "max_candidates": 2, "proposal": {**published["proposal"], "execution_feedback": True}}
            run = folder / "run"
            for _ in range(2):
                run_source_search(run, job, source, inputs, measure=lambda fn, values, settings: [1] * settings["samples"],
                                  backend=Backend())
            result = json.loads((run / "summary.json").read_bytes())
            self.assertEqual([row["outcome"] for row in result["attempts"]], ["within_noise", "keep_original"])
            self.assertEqual(result["completed_pairs"], 18)
        self.assertEqual(len(requests), 2)
        self.assertNotIn("visible_execution", requests[0])
        self.assertNotIn("held_out", json.dumps(requests[1]))
