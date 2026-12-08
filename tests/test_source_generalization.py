import unittest
from pathlib import Path

from kernalagent.experiment import load_object
from kernalagent.source_generalization import summarize_suite


class SourceGeneralizationTests(unittest.TestCase):
    def test_published_batch_recomputes_from_portable_evidence(self):
        root = Path(__file__).resolve().parents[1] / "portfolio" / "source-generalization"
        result = summarize_suite(root)
        self.assertEqual(result, load_object(root / "summary.json"))
        self.assertEqual(result["rates"], {
            "valid_patch": {"passed": 2, "total": 4},
            "hidden_pass_given_patch": {"passed": 1, "total": 2},
            "stable_acceleration": {"passed": 0, "total": 4},
        })
        rows = {row["id"]: row for row in result["rows"]}
        self.assertEqual(rows["centered_energy"]["outcome"], "correctness_failed")
        self.assertFalse(rows["centered_energy"]["correctness"]["held_out"]["passed"])
        self.assertEqual(rows["centered_energy"]["costs"]["gpu_pairs"], 0)
        self.assertEqual(rows["relu6"]["outcome"], "within_noise")
        self.assertEqual(rows["relu6"]["costs"]["gpu_pairs"], 18)
        self.assertTrue(all(row["costs"]["models"]["model_calls"] == 1 for row in rows.values()))
