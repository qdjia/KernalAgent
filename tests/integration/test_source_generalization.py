import json
import tempfile
import unittest
from pathlib import Path
from shutil import copyfile, copytree
from zipfile import ZipFile

from kernelagent.benchmarking.experiment import save_result
from kernelagent.benchmarking.pair import fingerprint
from kernelagent.studies.generalization import REPEATS, suite_metrics, summarize_suite

TESTS = Path(__file__).resolve().parents[1]


class SourceGeneralizationTests(unittest.TestCase):
    def test_rules_calls_patches_and_hidden_validation_have_separate_denominators(self):
        rule = {"rule_candidates": ["rms"], "stable_acceleration": True}
        model = {"rule_candidates": [], "valid_patch": True, "costs": {"models": {"model_calls": 1}},
                 "holdouts": ["hidden"], "correctness": {"hidden": {"passed": True}}, "stable_acceleration": False}
        for rows, counts, valid, hidden, stable, model_stable in (
            ([rule, {**model, "stable_acceleration": True}], (2, 1, 1), 1, 1, 2, 1),
            ([model, {**model, "valid_patch": False}, {**model, "correctness": {"hidden": {"passed": False}}},
              {**model, "costs": {"models": {"model_calls": 0}}}], (4, 0, 3), 2, 1, 0, 0),
        ):
            with self.subTest(counts=counts):
                total, covered, attempted = counts
                result = suite_metrics(rows)
                self.assertEqual(result["counts"], {"cases": total, "rule_covered": covered, "model_attempted": attempted})
                self.assertEqual(result["rates"], {
                    "valid_patch": {"passed": valid, "total": attempted},
                    "hidden_pass_given_patch": {"passed": hidden, "total": valid},
                    "stable_acceleration": {"passed": stable, "total": total},
                    "stable_acceleration_given_model": {"passed": model_stable, "total": attempted},
                })

    def test_portable_legacy_and_mixed_batches(self):
        # Original ReLU6 pair of bundles from 3b6c38d, portfolio/source-generalization.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            copytree(TESTS / "fixtures/relu6", root / "relu6")
            plan = {"protocol": 1, "model": "Qwen3.5-122B-A10B", "cases": [], "run_ids": {}}

            def add_case(name, phases, **fields):
                ids = plan["run_ids"][name] = {}
                for phase in phases:
                    with ZipFile(root / name / f"{phase}.zip") as archive:
                        run = json.loads(archive.read("summary.json"))
                    ids[phase] = run["run_id"]
                    if phase == "rules":
                        plan["cases"].append({"id": name, **fields, **run["limits"], **{
                            key: run[key] for key in ("entry", "source_sha256", "inputs_sha256")}})

            def seal():
                save_result(root / "plan.json", {"result": plan, "sha256": fingerprint(plan)})

            add_case("relu6", ("rules", "model"), family="activation", case_type="already_fast",
                     visible=["visible"], holdouts=["held_out"])
            seal()
            row, = summarize_suite(root)["rows"]
            self.assertEqual(row["outcome"], "within_noise")
            self.assertTrue(row["correctness"]["held_out"]["passed"])
            self.assertEqual(row["costs"]["gpu_pairs"], 18)
            self.assertEqual(row["costs"]["models"]["model_calls"], 1)

            plan.update(protocol=2, proposal_strategy="legacy")
            (root / "rms").mkdir()
            phases = ("rules", *REPEATS)
            for number, phase in enumerate(phases, 61):
                copyfile(TESTS.parent / f"portfolio/source-rmsnorm/calibration/{number}.zip", root / "rms" / f"{phase}.zip")
            add_case("rms", phases, family="normalization", case_type="rule")
            seal()
            mixed = summarize_suite(root)
            self.assertEqual(mixed["counts"], {"cases": 2, "rule_covered": 1, "model_attempted": 1})
            self.assertEqual(mixed["rates"]["valid_patch"], {"passed": 1, "total": 1})
            self.assertEqual(mixed["rates"]["hidden_pass_given_patch"], {"passed": 1, "total": 1})
            self.assertTrue(mixed["rows"][1]["stable_acceleration"])
            self.assertEqual(mixed["rates"]["stable_acceleration"], {"passed": 1, "total": 2})
            self.assertEqual(mixed["rates"]["stable_acceleration_given_model"], {"passed": 0, "total": 1})

            changed = {**plan, "proposal_strategy": "contextual"}
            save_result(root / "plan.json", {"result": changed, "sha256": fingerprint(plan)})
            with self.assertRaisesRegex(ValueError, "plan fingerprint"):
                summarize_suite(root)
            seal()
            copyfile(root / "rms/rules.zip", root / "rms/repeat-1.zip")
            with self.assertRaisesRegex(ValueError, "frozen case: rms/repeat-1"):
                summarize_suite(root)
            plan["run_ids"]["rms"]["repeat-1"] = plan["run_ids"]["rms"]["rules"]
            seal()
            with self.assertRaisesRegex(ValueError, "run identity"):
                summarize_suite(root)
