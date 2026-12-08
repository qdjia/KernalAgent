import json
import unittest
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from kernalagent.experiment import load_object, save_result
from kernalagent.pair import fingerprint
from kernalagent.source_generalization import REPEATS, summarize_suite

PORTFOLIO = Path(__file__).resolve().parents[1] / "portfolio"


class SourceGeneralizationTests(unittest.TestCase):
    def test_published_batch_recomputes_from_portable_evidence(self):
        root = PORTFOLIO / "source-generalization"
        result = summarize_suite(root)
        archived = load_object(root / "summary.json")
        self.assertEqual(result["rows"], archived["rows"])
        self.assertEqual(archived["rates"], {key: result["rates"][key] for key in archived["rates"]})
        self.assertEqual(result["counts"], {"cases": 4, "rule_covered": 0, "model_attempted": 4})
        rows = {row["id"]: row for row in result["rows"]}
        self.assertEqual(rows["centered_energy"]["outcome"], "correctness_failed")
        self.assertFalse(rows["centered_energy"]["correctness"]["held_out"]["passed"])
        self.assertEqual(rows["centered_energy"]["costs"]["gpu_pairs"], 0)
        self.assertEqual(rows["relu6"]["outcome"], "within_noise")
        self.assertEqual(rows["relu6"]["costs"]["gpu_pairs"], 18)
        self.assertTrue(all(row["costs"]["models"]["model_calls"] == 1 for row in rows.values()))

    def test_mixed_batch_counts_only_the_actual_model_proposal(self):
        old = PORTFOLIO / "source-generalization"
        plan = load_object(old / "plan.json")["result"]
        relu, = [item for item in plan["cases"] if item["id"] == "relu6"]
        plan.update(protocol=2, proposal_strategy="legacy", cases=[relu], run_ids={"relu6": plan["run_ids"]["relu6"]})
        calibration = PORTFOLIO / "source-rmsnorm" / "calibration"
        with TemporaryDirectory(prefix="ka-m-") as temp:
            root = Path(temp)
            (root / "relu6").mkdir()
            (root / "rms").mkdir()
            for phase in ("rules", "model"):
                copyfile(old / "relu6" / f"{phase}.zip", root / "relu6" / f"{phase}.zip")
            summaries = {}
            for phase, number in zip(("rules", *REPEATS), (61, 62, 63, 64), strict=True):
                path = calibration / f"{number}.zip"
                copyfile(path, root / "rms" / f"{phase}.zip")
                with ZipFile(path) as bundle:
                    summaries[phase] = json.loads(bundle.read("summary.json"))
            rule = summaries["rules"]
            plan["cases"].append({"id": "rms", "family": "normalization", "case_type": "historical_rule", **{
                key: rule[key] for key in ("entry", "source_sha256", "inputs_sha256")}, **rule["limits"]})
            plan["run_ids"]["rms"] = {phase: run["run_id"] for phase, run in summaries.items()}
            save_result(root / "plan.json", {"sha256": fingerprint(plan), "result": plan})
            mixed = summarize_suite(root)
        self.assertEqual(mixed["counts"], {"cases": 2, "rule_covered": 1, "model_attempted": 1})
        self.assertEqual(mixed["rates"]["valid_patch"], {"passed": 1, "total": 1})
        self.assertEqual(mixed["rates"]["hidden_pass_given_patch"], {"passed": 1, "total": 1})
        self.assertEqual(mixed["rates"]["stable_acceleration"]["total"], 2)
        self.assertEqual(mixed["rates"]["stable_acceleration_given_model"], {"passed": 0, "total": 1})
