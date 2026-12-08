import json
import tempfile
import unittest
from pathlib import Path

from kernalagent.decision import CallJournal
from kernalagent.model_api import ModelReply, model_settings
from kernalagent.source_proposals import apply_proposal, propose, visible_evidence
from kernalagent.source_search import search

SOURCE = "import torch\n\ndef entry(x, up):\n    gate = x * torch.sigmoid(x)\n    return gate * up\n"
FACT = {"id": "shown/op-1", "line": 4, "cuda_us": 10}
PATCH = {"start_line": 4, "end_line": 5, "replacement": "return torch.nn.functional.silu(x) * up",
         "hypothesis": "Remove a temporary tensor.", "fact_ids": [FACT["id"]]}


class ProposalTests(unittest.TestCase):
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
