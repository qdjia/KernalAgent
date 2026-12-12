import unittest

from kernalagent.source_generalization import suite_metrics


class SourceGeneralizationTests(unittest.TestCase):
    def test_rules_calls_patches_and_hidden_validation_have_separate_denominators(self):
        rule = {"rule_candidates": ["rms"], "stable_acceleration": True}
        model = {"rule_candidates": [], "valid_patch": True, "costs": {"models": {"model_calls": 1}},
                 "holdouts": ["hidden"], "correctness": {"hidden": {"passed": True}}, "stable_acceleration": False}
        for rows, counts, valid, hidden, stable in (
            ([rule, model], (2, 1, 1), 1, 1, 1),
            ([model, {**model, "valid_patch": False}, {**model, "correctness": {"hidden": {"passed": False}}},
              {**model, "costs": {"models": {"model_calls": 0}}}], (4, 0, 3), 2, 1, 0),
        ):
            with self.subTest(counts=counts):
                total, covered, attempted = counts
                result = suite_metrics(rows)
                self.assertEqual(result["counts"], {"cases": total, "rule_covered": covered, "model_attempted": attempted})
                self.assertEqual(result["rates"], {
                    "valid_patch": {"passed": valid, "total": attempted},
                    "hidden_pass_given_patch": {"passed": hidden, "total": valid},
                    "stable_acceleration": {"passed": stable, "total": total},
                    "stable_acceleration_given_model": {"passed": 0, "total": attempted},
                })
