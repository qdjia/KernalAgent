import ast
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from kernalagent.source_rules import find_rewrites, rewrite_source
from kernalagent.source_runtime import guard, validate_inputs
from kernalagent.source_task import measure_pairs, review_results

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "source"


class SourceTests(unittest.TestCase):
    def test_local_rewrites_preserve_masked_attention(self):
        for stem, entry, expected in (("fused_softmax", "probabilities", "torch.softmax(logits, dim=-1)"),
                                      ("unmasked_attention", "unmasked_attention", "dropout_p=0.0, is_causal=False"),
                                      ("masked_attention", "masked_attention", None)):
            source = (EXAMPLES / f"{stem}.py").read_text(encoding="utf-8")
            rules = find_rewrites(source, entry)
            if expected:
                self.assertEqual(len(rules), 1)
                result = rewrite_source(source, entry, rules[0])
                self.assertIn(expected, result)
                if entry == "unmasked_attention":
                    self.assertIn("scale=0.125).contiguous()", result)
                ast.parse(result)
            else:
                self.assertEqual(rules, [])

    def test_argument_and_sdpa_backend_constraints(self):
        import json

        raw = json.loads((EXAMPLES / "unmasked_attention.json").read_text(encoding="utf-8"))
        source = (EXAMPLES / "unmasked_attention.py").read_text(encoding="utf-8")
        raw["scenarios"][0]["args"][0]["device"] = "cpu"
        with self.assertRaisesRegex(ValueError, "use CUDA"):
            validate_inputs(raw, source, "unmasked_attention")
        raw["scenarios"][0]["args"][0].update(device="cuda", shape=[1, 1, 512, 64])
        rule = find_rewrites(source, "unmasked_attention")[0]
        self.assertIn("without GQA", guard(rule, ["query", "key", "value"], raw["scenarios"]))

    def test_reviewer_cannot_accept_failed_correctness(self):
        class Journal:
            def call(self, turn, role, settings, backend, prompt, payload, validate):
                self.payload = payload
                validate({"verdict": "accept", "evidence": ["correctness/example"]})

        journal = Journal()
        with self.assertRaisesRegex(ValueError, "conflicts with correctness"):
            review_results({"mode": "adaptive"}, journal, {"example": {"passed": False}}, {}, {"id": "sdpa:L5"})
        self.assertEqual(journal.payload["candidate"]["id"], "sdpa:L5")

    def test_subprocess_exit_preserves_pair_and_does_not_measure_it_again(self):
        with tempfile.TemporaryDirectory() as home:
            child = Path(__file__).with_name("source_crash_worker.py")
            worker = subprocess.run([sys.executable, str(child), "fixture", home], capture_output=True, timeout=20)
            self.assertEqual(worker.returncode, 91, worker.stderr)
            root = Path(home)
            committed = list((root / "pairs").glob("*.json"))
            self.assertEqual(len(committed), 1)
            before = committed[0].read_bytes()
            calls = []

            def measure(value, *_):
                calls.append(value)
                return [float(value)]

            result = measure_pairs(root, "case", {"baseline": 2, "candidate": 1}, (), {"rounds": 2},
                                   "fixture", lambda *_: None, measure=measure)
            self.assertEqual(result["reused_pairs"], 1)
            self.assertEqual(len(result["pairs"]), 6)
            self.assertEqual(len(calls), 10)
            self.assertEqual(committed[0].read_bytes(), before)
