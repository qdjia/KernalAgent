import json
import tempfile
import unittest
from pathlib import Path

from kernelagent.agent.decision import CallJournal
from kernelagent.agent.model_api import ModelReply, model_settings
from kernelagent.evidence.portfolio import sha256
from kernelagent.analysis.execution import execution_comparison, execution_facts, execution_signature, validate_execution
from kernelagent.optimization.proposals import propose
from kernelagent.agent.runner import run_source_search

try:
    import torch
except ImportError:
    torch = None

EXAMPLES = Path(__file__).resolve().parents[2] / "examples/source-proposal-revision"
PLAN = {"holdouts": ["held_out"], "frozen": None, "strategy": "contextual", "filename": "normalized_blend.py"}


class SourceExecutionTests(unittest.TestCase):
    def test_division_overload_is_not_a_new_execution_sequence(self):
        row = {"sequence": [{"operator": "aten.div.Tensor", "distinct_outputs": []}], "dispatch_count": 3,
               "kernel_count": 3, "kernel_names": ["division"] * 3, "device_copy_or_set_events": 0}
        other = {**row, "sequence": [{"operator": "aten.div.Tensor_mode", "distinct_outputs": []}]}
        self.assertEqual(execution_signature(row), execution_signature(other))
        self.assertNotEqual(execution_signature(row), execution_signature({**other, "kernel_names": ["different"] * 3}))

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA required")
    def test_variable_invocations_do_not_claim_a_repeated_sequence(self):
        from benchmarks.evaluate_feedback import workload
        from kernelagent.runtime.inputs import validate_inputs

        source = "import torch\nturn = iter([True, False, True])\ndef compute(x):\n    return x.sin() if next(turn) else x.cos().abs()"
        raw = json.loads(workload("gate")[1])
        settings = validate_inputs(raw, source, "compute")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "op.py"
            path.write_bytes(source.encode())
            result = execution_comparison(dict(baseline=path, candidate=path), "compute", settings, raw, ["selection"])
        scene = result["scenarios"]["visible"]
        validate_execution(result, "compute", {"visible": scene["input_sha256"]}, source, source)
        self.assertEqual(scene["candidate"]["dispatch_count"], 4)
        self.assertIsNone(execution_signature(scene["candidate"]))
        self.assertEqual(set(execution_facts(result)), {"execution/visible/candidate/limitation",
                                                        "execution/visible/baseline/limitation"})

    def test_revision_can_keep_original_with_only_visible_execution_citations(self):
        source = (EXAMPLES / PLAN["filename"]).read_text(encoding="utf-8")
        plan = {**PLAN, "revision_seed": {"execution_feedback": True}}
        facts = {"visible/op": {"id": "visible/op", "line": 9, "cuda_us": 1}}
        layouts = {"visible": [{"shape": [8]}] * 2}
        previous = {"candidate_sha256": "seed", "correctness": {"held_out": {"passed": True}}, "measurements": {}}
        choice = {"audit": {}, "proposal": None}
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
            action = propose(source, "normalized_blend", "preserve the result", [previous], [choice],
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
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            source = EXAMPLES / PLAN["filename"]
            inputs = source.with_suffix(".json")

            class Backend:
                source = "scripted"

                def complete(self, role, settings, prompt, payload):
                    requests.append(payload)
                    if len(requests) == 1:
                        ref = next(row["id"] for row in payload["hotspots"] if row["line"] == 9)
                        reply = {"start_line": 9, "end_line": 9, "fact_ids": [ref],
                                 "replacement": "return torch.div(numerator, denominator)",
                                 "hypothesis": "Use explicit division."}
                    else:
                        reply = {"keep_original": "Neither timing nor the trace supports another edit.",
                                 "fact_ids": [payload["hotspots"][0]["id"]],
                                 "execution_fact_ids": ["execution/visible/candidate/totals"]}
                    return ModelReply(json.dumps(reply), {})

            job = {"run_id": "live-test", "entry": "normalized_blend", "mode": "planner", "goal": "preserve output",
                   "filename": PLAN["filename"], "source_sha256": sha256(source), "inputs_sha256": sha256(inputs),
                   "budget": 36, "max_candidates": 2, "proposal": {**PLAN, "execution_feedback": True}}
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
