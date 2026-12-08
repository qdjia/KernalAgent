import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from kernalagent.attention_input import pack_tensor
from kernalagent.decision import CallJournal
from kernalagent.model_api import ModelReply, model_settings
from kernalagent.portfolio import sha256
from kernalagent.source_proposals import apply_proposal, propose, visible_evidence
from kernalagent.source_replay import captured_digests
from kernalagent.source_runtime import checked_call, measure_entry
from kernalagent.source_search import run_source_search, search, trial_pairs
from kernalagent.source_task import check_candidate

try:
    import torch
except ImportError:
    torch = None

SOURCE = "import torch\n\ndef entry(x, up):\n    gate = x * torch.sigmoid(x)\n    return gate * up\n"
FACT = {"id": "shown/op-1", "line": 4, "cuda_us": 10}
PATCH = {"start_line": 4, "end_line": 5, "replacement": "return torch.nn.functional.silu(x) * up",
         "hypothesis": "Remove a temporary tensor.", "fact_ids": [FACT["id"]]}


class ProposalTests(unittest.TestCase):
    @unittest.skipIf(torch is None, "PyTorch required")
    def test_baseline_execution_error_remains_a_task_error(self):
        def baseline():
            raise RuntimeError("baseline failed")

        with self.assertRaisesRegex(RuntimeError, "baseline failed"):
            check_candidate(baseline, Mock(), (), {})

    def test_patch_boundaries_and_operation_contract(self):
        facts = {FACT["id"]: FACT}
        changed = apply_proposal(SOURCE, "entry", PATCH, facts)
        self.assertEqual(changed.splitlines()[:3], SOURCE.splitlines()[:3])
        for patch in ({**PATCH, "start_line": 3}, {**PATCH, "replacement": "return open(x)"},
                      {**PATCH, "replacement": "return torch.nn.functional.silu(x.__dict__)"},
                      {**PATCH, "fact_ids": ["hidden/op-1"]}):
            with self.assertRaises(ValueError):
                apply_proposal(SOURCE, "entry", patch, facts)

    def test_invalid_proposal_is_revised_without_exposing_holdout(self):
        calls = []

        class Backend:
            source = "scripted"

            def complete(self, role, settings, prompt, payload):
                calls.append(payload)
                reply = {**PATCH, "replacement": "return ("} if len(calls) == 1 else PATCH
                return ModelReply(json.dumps(reply), {})

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan = {"holdouts": ["hidden"], "frozen": None}
            spec = {"scenarios": [{"name": "shown", "args": [{"shape": [32]}]},
                                  {"name": "hidden", "args": [{"shape": [86753]}]}]}
            profiles = [{"name": "shown", "rows": [FACT]}, {"name": "hidden", "rows": [{**FACT, "id": "hidden/op-1"}]}]
            facts, layouts = visible_evidence(profiles, spec, plan["holdouts"])
            journal = CallJournal(root / "calls.sqlite3", "test")
            model = model_settings("planner")
            backend = Backend()
            verified = []

            def choose(slot, previous, choices, turn):
                return propose(SOURCE, "entry", "lower latency", previous, choices, slot, plan, facts, layouts, journal, model, turn, backend)

            def attempt(folder, candidate, update):
                patch = candidate["proposal"]
                if patch:
                    verified.append(apply_proposal(SOURCE, "entry", patch, facts))
                return {"candidate_id": candidate["id"], "correctness": {}, "measurements": {},
                        "score": 2 if patch else None, "outcome": "passed" if patch else "proposal_rejected"}

            result = search(root, {"eligible": [{"id": "proposal-1"}, {"id": "proposal-2"}]},
                            {"pair_budget": 12, "pairs_per_candidate": 6, "max_candidates": 2}, model, "test", "plan",
                            journal, attempt, lambda *_: None, backend=backend, propose_candidate=choose)
        self.assertEqual(len(verified), 1)
        self.assertEqual(result["selected"], "proposal-2")
        self.assertEqual(result["remaining_budget"], 12)
        self.assertIn("replacement syntax", calls[1]["previous_attempts"][0]["rejection"])
        self.assertNotIn("86753", json.dumps(calls))
        self.assertNotIn("hidden/op-1", json.dumps(calls))

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA required")
    def test_cuda_revision_validates_and_times_original_inputs(self):
        for replacement, reason, failed_base in (
            ("return torch.addcmul(base, delta, gain, out=base)", "entry mutated an input tensor", 7),
            ("return base + delta * gain + 1 / 0", "ZeroDivisionError: division by zero", 1),
        ):
            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                source, spec = root / "source.py", root / "inputs.json"
                source.write_bytes(b"import torch\n\ndef entry(base, delta, gain):\n    return base + delta * gain\n")
                scenarios = []
                for name, shape in (("shown", (2, 3)), ("hidden", (3, 4))):
                    values = [torch.full(shape, value, dtype=torch.float32).T for value in (1, 2, 3)]
                    scenarios.append({"name": name, "capture": {
                        "format": "operator_replay_v1", "args": [{"tensor": pack_tensor(value)} for value in values],
                        "output": pack_tensor(values[0] + values[1] * values[2]),
                        "workload": {"model": "residual-fixture", "revision": "test", "stage": "fixture", "layer": 0,
                                     "upstream_symbol": "fixture.entry", "upstream_url": "https://example.com/fixture.py",
                                     "prompt_source": "fixture", "source_sha256": sha256(source)},
                    }})
                spec.write_text(json.dumps({"rounds": 2, "warmup": 2, "samples": 5, "block_size": 2,
                                            "scenarios": scenarios}), encoding="utf-8")
                job = {"run_id": "revision", "entry": "entry", "source_sha256": sha256(source),
                       "inputs_sha256": sha256(spec), "mode": "rules", "goal": "fuse residual update",
                       "filename": "source.py", "max_candidates": 2, "budget": 12,
                       "proposal": {"holdouts": ["hidden"], "frozen": None, "filename": "source.py"}}
                calls, failed, checked = [], [], {}
                measurement_calls = 0

                class Backend:
                    source = "scripted"

                    def complete(self, role, settings, prompt, payload):
                        calls.append(payload)
                        reply = {"start_line": 4, "end_line": 4,
                                 "replacement": replacement if len(calls) == 1 else "return torch.addcmul(base, delta, gain)",
                                 "hypothesis": "Fuse the residual into one PyTorch operation.",
                                 "fact_ids": [payload["hotspots"][0]["id"]]}
                        return ModelReply(json.dumps(reply), {})

                def observe_check(function, inputs):
                    path = Path(function.__code__.co_filename)
                    try:
                        output = checked_call(function, inputs)
                    except (ValueError, ZeroDivisionError):
                        if path.parent.name == "01":
                            failed.append(inputs)
                        raise
                    if path.parent.name == "02" and path.name == "candidate.py":
                        original = next(case["capture"]["args"] for case in scenarios
                                        if case["capture"]["args"][0]["tensor"]["shape"] == list(inputs[0].shape))
                        self.assertEqual([{"tensor": pack_tensor(arg)} for arg in inputs], original)
                        self.assertTrue(all(inputs is not previous for previous in failed))
                    checked.setdefault(id(inputs), {})[path.name] = output[1][0, 0].item()
                    return output

                def measure(function, inputs, settings):
                    nonlocal measurement_calls
                    self.assertEqual(checked[id(inputs)], {"original.py": 7, "candidate.py": 7})
                    measurement_calls += 1
                    return measure_entry(function, inputs, settings)

                run = root / "run"
                with patch("kernalagent.source_task.checked_call", side_effect=observe_check):
                    run_source_search(run, job, source, spec, measure=measure, backend=Backend())
                summary = json.loads((run / "summary.json").read_bytes())
                first, second = summary["attempts"]
                self.assertEqual([trial["candidate_id"] for trial in (first, second)], ["proposal-1", "proposal-2"])
                self.assertEqual(first["outcome"], "correctness_failed")
                self.assertEqual(len(failed), 2)
                self.assertEqual([inputs[0][0, 0].item() for inputs in failed], [failed_base] * 2)
                self.assertEqual(trial_pairs(first), [])
                self.assertFalse(list((run / first["folder"]).glob("pairs/*.json")))
                self.assertEqual(len(calls), 2)
                self.assertIn(reason, calls[1]["previous_attempts"][0]["correctness"]["shown"]["reason"])
                self.assertEqual([check["max_abs_error"] for check in second["correctness"].values()], [0, 0])
                self.assertEqual(measurement_calls, 24)
                for case in summary["inputs"]["scenarios"]:
                    pairs = second["measurements"][case["name"]]["pairs"]
                    self.assertEqual(len(pairs), 6)
                    for pair in pairs:
                        record = json.loads((run / pair["evidence"]).read_bytes())["result"]
                        self.assertEqual(record["binding"]["input_sha256"], captured_digests(case))
                self.assertEqual(summary["inputs_sha256"], sha256(spec))
                self.assertEqual(summary["completed_pairs"], 12)
                self.assertEqual(summary["remaining_budget"], 0)
                print(f"{torch.cuda.get_device_name()}: {first['correctness']['shown']['reason']}; "
                      f"base after rejection={failed_base}; revision baseline=candidate=7; "
                      f"pairs={len(trial_pairs(first))}+{summary['completed_pairs']}; "
                      f"budget={summary['limits']['pair_budget']}->{summary['remaining_budget']}")
