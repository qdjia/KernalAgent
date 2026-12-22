import os
import shutil
import tempfile
import unittest
from kernelagent.evidence.portfolio import expanded_evidence
from pathlib import Path

from kernelagent.benchmarking.pair import check_output_path
from kernelagent.evidence.portfolio import verify_evidence


class PortfolioTests(unittest.TestCase):
    def test_relocated_bundle_recomputes_and_detects_a_modified_artifact(self):
        source = Path(__file__).resolve().parents[2] / "portfolio" / "live"
        with tempfile.TemporaryDirectory(prefix="ka-") as temporary, expanded_evidence(source) as original:
            root = Path(temporary)
            bundle = shutil.copytree(original, root / "b")
            result = verify_evidence(bundle, root / "recomputed.json")
            self.assertEqual(result["pairs"], 13)
            self.assertEqual(set(result["comparisons"]), {"synthetic", "resnet18"})
            raw = next(bundle.glob("*/ab/*/*/attempts/*/1-*.json"))
            with raw.open("ab") as stream:
                stream.write(b" ")
            with self.assertRaisesRegex(ValueError, "manifest mismatch"):
                verify_evidence(bundle)

    @unittest.skipUnless(os.name == "nt", "Windows fallback path limit")
    def test_windows_long_path_fails_before_creating_output(self):
        with tempfile.TemporaryDirectory(prefix="ka-") as temporary:
            output = Path(temporary) / ("x" * 250) / "more"
            with self.assertRaisesRegex(ValueError, "Use a short root"):
                check_output_path(output)
            self.assertFalse(output.parent.exists())
