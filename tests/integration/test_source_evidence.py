import tempfile
import shutil
import unittest
from pathlib import Path
from shutil import unpack_archive

from kernalagent.benchmarking.experiment import load_object, save_result, save_text
from kernalagent.evidence.portfolio import sha256
from kernalagent.evidence.archive import export_source_zip
from kernalagent.evidence.artifacts import prune, recover_archive
from kernalagent.benchmarking.pair import execution_lock
from kernalagent.studies.calibration import summarize_runs
from kernalagent.evidence.verify import open_source_evidence, verify_source_evidence
from kernalagent.runtime.trials import verify_candidate_files
from kernalagent.workbench.service import SOURCE_CALIBRATIONS, Workbench

PORTFOLIO = Path(__file__).resolve().parents[2] / "portfolio"


def reseal(folder):
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    save_text(folder / "SHA256SUMS", "".join(f"{sha256(p)}  {p.relative_to(folder).as_posix()}\n" for p in files))


class SourceEvidenceTests(unittest.TestCase):
    def test_corrupt_archive_never_finishes_or_reexecutes(self):
        from unittest.mock import patch
        from zipfile import ZipFile
        from kernalagent.workbench.worker import run

        with tempfile.TemporaryDirectory() as tmp:
            service = Workbench(Path(tmp))
            uid = "1" * 32
            folder = service.job_dir(uid)
            directory = service.run_dir(uid)
            directory.mkdir()
            packed = directory / "evidence.zip"
            with ZipFile(packed, "w"):
                pass
            empty = packed.read_bytes()
            with ZipFile(packed, "w") as package:
                package.writestr("SHA256SUMS", "abc  original.py\n")
                package.writestr("original.py", "corrupt")
            for data in (empty, packed.read_bytes(), b"not zip", (PORTFOLIO / "compiled-chain/evidence.zip").read_bytes()):
                with self.subTest(size=len(data)), patch("kernalagent.agent.runner.run_source", side_effect=AssertionError) as run_gpu:
                    packed.write_bytes(data)
                    save_result(folder / "job.json", dict(worker="finished", run_id=uid, kind="source", attempt="a"))
                    run(service.root, uid, "a", archive=True)
                    run_gpu.assert_not_called()
                    self.assertEqual(service.read_job(uid)["worker"], "invalid_evidence")
                    self.assertEqual(service.status(uid)["status"], "failed")
                    self.assertEqual(packed.read_bytes(), data)

    def test_explicit_archive_repair_requires_complete_loose_evidence(self):
        with tempfile.TemporaryDirectory() as tmp, open_source_evidence(PORTFOLIO / "compiled-chain/evidence.zip") as (bundle, proof):
            service = Workbench(tmp)
            uid = proof["run_id"]
            folder = service.run_dir(uid)
            folder.mkdir()
            save_result(service.job_dir(uid) / "job.json", dict(kind="source", run_id=uid, worker="invalid_evidence"))
            archive = folder / "evidence.zip"
            archive.write_bytes(b"damaged")
            with self.assertRaises(ValueError):
                recover_archive(service.root, uid)
            self.assertEqual(archive.read_bytes(), b"damaged")
            shutil.copytree(bundle, folder, dirs_exist_ok=True, ignore=shutil.ignore_patterns("SHA256SUMS"))
            result = recover_archive(service.root, uid)
            self.assertEqual((folder / result["backup"]).read_bytes(), b"damaged")
            self.assertEqual(service.status(uid)["status"], "finished")
            self.assertEqual(prune(service.root, apply=True)["net_files"], 0)

    def test_compact_only_verified_finished_runs_and_resume_unlink(self):
        archive = PORTFOLIO / "compiled-chain/evidence.zip"
        with tempfile.TemporaryDirectory() as tmp, open_source_evidence(archive) as (source, proof):
            root = Path(tmp)
            uid = proof["run_id"]
            control = root / ".jobs" / uid
            control.mkdir(parents=True)
            lock = control / "worker.lock"
            lock.touch()
            job = dict(kind="source", run_id=uid, worker="running", search_version=2)
            save_result(control / "job.json", job)
            run = root / uid
            shutil.copytree(source, run, ignore=shutil.ignore_patterns("SHA256SUMS"))
            (run / "optimization.lock").touch()
            asset = run / "external.json"
            asset.write_bytes(b"{}")
            self.assertEqual(prune(root, apply=True)["runs"], 0)
            save_result(control / "job.json", dict(job, worker="finished"))
            with execution_lock(lock):
                self.assertEqual(prune(root, apply=True)["runs"], 0)
            preview = prune(root)
            self.assertGreater(preview["saved_bytes"], 0)
            self.assertFalse((run / "evidence.zip").exists())
            self.assertEqual(prune(root, apply=True)["net_files"], preview["net_files"])
            self.assertEqual(asset.read_bytes(), b"{}")
            self.assertEqual(Workbench(root).status(uid)["committed"], proof["pairs"])
            self.assertEqual(export_source_zip(run), (run / "evidence.zip").read_bytes())
            # A crash may leave loose members next to a committed archive.
            candidate = run / "candidate.py"
            candidate.write_bytes(b"changed")
            self.assertEqual(prune(root, apply=True)["skipped"]["unverified"], 1)
            self.assertTrue(candidate.exists())
            shutil.copyfile(source / "candidate.py", candidate)
            self.assertEqual(prune(root, apply=True)["net_files"], 1)
            with open_source_evidence(run) as (_, archived):
                self.assertEqual(archived, proof)

    def test_resealed_patch_must_match_the_measured_rewrite(self):
        for archive in ("source-softmax.zip", "source-search/evidence.zip", "source-rmsnorm/evidence.zip",
                        "source-eager-attention/evidence.zip", "source-model-proposal/evidence.zip"):
            with self.subTest(archive=archive), open_source_evidence(PORTFOLIO / archive) as (folder, proof):
                self.assertTrue(proof["recommended"])
                summary = load_object(folder / "summary.json")
                patches = [folder / "patch.diff"]
                if "attempts" in summary:
                    winner = next(t for t in summary["attempts"] if t["candidate_id"] == summary["selected"])
                    patches.append(folder / winner["folder"] / "patch.diff")
                for path in patches:
                    path.write_bytes(path.read_bytes() + b"+unmeasured change\n")
                reseal(folder)
                with self.assertRaisesRegex(ValueError, "diff differs"):
                    verify_source_evidence(folder)

    def test_patch_target_and_missing_final_newline(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "candidate.py").write_bytes(b"new")
            patch = folder / "patch.diff"
            marker = b"\\ No newline at end of file\n"
            body = b"@@ -1 +1 @@\n-old\n" + marker + b"+new\n" + marker
            patch.write_bytes(b"--- a/entry.py\n+++ b/entry.py\n" + body)
            verify_candidate_files(folder, "old", "new", "entry.py")
            with self.assertRaisesRegex(ValueError, "diff differs"):
                verify_candidate_files(folder, "old", "new", "other.py")
            patch.write_bytes(b"--- a/../entry.py\n+++ b/../entry.py\n" + body)
            with self.assertRaisesRegex(ValueError, "basename"):
                verify_candidate_files(folder, "old", "new", None)

    def test_unselected_trial_is_also_verified(self):
        with open_source_evidence(PORTFOLIO / "source-search/evidence.zip") as (folder, proof):
            trials = load_object(folder / "summary.json")["attempts"]
            other, = [t for t in trials if t["candidate_id"] != proof["selected"]]
            patch = folder / other["folder"] / "patch.diff"
            patch.write_bytes(patch.read_bytes() + b"+unmeasured change\n")
            reseal(folder)
            with self.assertRaisesRegex(ValueError, "diff"):
                verify_source_evidence(folder)

    def test_legacy_candidate_and_patch_cannot_be_replaced_together(self):
        with open_source_evidence(PORTFOLIO / "source-softmax.zip") as (folder, _):
            (folder / "candidate.py").write_bytes((folder / "original.py").read_bytes())
            (folder / "patch.diff").write_bytes(b"")
            reseal(folder)
            with self.assertRaisesRegex(ValueError, "candidate differs"):
                verify_source_evidence(folder)

    def test_legacy_pair_must_belong_to_the_reconstructed_candidate(self):
        with open_source_evidence(PORTFOLIO / "source-softmax.zip") as (folder, _):
            path = next((folder / "pairs").glob("*.json"))
            record = load_object(path)
            save_result(path, {**record, "identity": "0" * 64})
            reseal(folder)
            with self.assertRaisesRegex(ValueError, "sealed fingerprint"):
                verify_source_evidence(folder)

    def test_published_calibrations_match_independent_raw_pairs(self):
        batches = {
            "llama_rms_norm": ("61", "62", "63", "64", "65", "66"),
            "llama_eager_attention": ("evidence", "72", "73", "74"),
            "residual_update": ("evidence", "85", "86", "87"),
        }
        for entry, names in batches.items():
            with self.subTest(entry=entry), tempfile.TemporaryDirectory() as temp:
                summary = SOURCE_CALIBRATIONS[entry]
                runs = [Path(temp) / name for name in names]
                for run in runs:
                    unpack_archive(summary.with_name(run.name + ".zip"), run)
                self.assertEqual(summarize_runs(runs), load_object(summary))
