"""Run Kineto in fresh workers, including the restart at a committed GPU pair."""
import json
import subprocess
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import torch

from kernalagent.agent.runner import run_source
from kernalagent.benchmarking.experiment import load_object
from kernalagent.evidence.archive import export_source_zip
from kernalagent.runtime import trials
from kernalagent.runtime.triton import Direct
from kernalagent.workbench.service import Workbench


def worker(root, uid, stage):
    service = Workbench(root)
    job = service.read_job(uid)
    folder = service.job_dir(uid)
    args = service.run_dir(uid), job, folder / "source.py", folder / "inputs.json"
    write = trials.save_result

    def interrupt(path, data):
        write(path, data)
        if path.stem == "visible-aa-candidate-1":
            raise InterruptedError

    if stage == "interrupt":
        with patch.object(trials, "save_result", interrupt):
            try:
                run_source(*args)
            except InterruptedError:
                return
            raise AssertionError("expected a real committed Triton pair")
    initialize = Direct.__init__

    def faulty(self, fn, name):
        initialize(self, fn, name)
        launch = fn.__globals__["_launch"]
        fn.__globals__["_launch"] = lambda *args: launch(*args) + 1

    with patch.object(Direct, "__init__", faulty if stage == "fault" else initialize):
        run_source(*args)


@unittest.skipUnless(torch.cuda.is_available() and find_spec("triton"), "CUDA and Triton required")
class FusionTests(unittest.TestCase):
    def test_committed_launches_and_persistent_restart_veto(self):
        def scene(name, seed):
            return dict(name=name, seed=seed, args=[dict(shape=[257, 129], dtype="float32", device="cuda")])

        source = "import torch\ndef mix(t): return t.sigmoid() * t + 0.125\n"
        spec = dict(scenarios=[scene("visible", 7), scene("selection", 11)], final=scene("final", 13),
                    warmup=2, samples=5, block_size=2, rounds=2)
        for backend, stage in (("auto", "resume"), ("triton", "fault")):
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as root:
                uid = uuid4().hex
                service = Workbench(root)
                with patch("kernalagent.workbench.service.subprocess.Popen"):
                    service.submit_source(uid, "op.py", source, json.dumps(spec), "mix", "test", backend=backend,
                                          max_candidates=1, compile_budget=1)
                cmd = [sys.executable, "-m", "tests.gpu.test_fusion", root, uid]
                subprocess.run([*cmd, "interrupt"], check=True)
                run = service.run_dir(uid)
                committed = next(run.rglob("visible-aa-candidate-1.json"))
                before = committed.read_bytes(), committed.stat().st_mtime_ns
                subprocess.run([*cmd, stage], check=True)
                summary = load_object(run / "summary.json")
                self.assertEqual(before, (committed.read_bytes(), committed.stat().st_mtime_ns))
                self.assertEqual(summary["compiler"]["restarts"], 1)
                self.assertEqual(summary["compiler"]["plans"], 1)
                trial, = summary["attempts"]
                self.assertEqual(trial["correctness"]["visible"]["execution"]["actual"], "triton")
                if stage == "fault":
                    self.assertEqual(trial["restart_failure"]["kind"], "numeric")
                    self.assertEqual(summary["completed_pairs"], 3)
                    self.assertFalse(summary["recommended"])
                    self.assertFalse((run / "candidate.py").exists())
                    subprocess.run([*cmd, "resume"], check=True)
                    self.assertEqual(load_object(run / "summary.json"), summary)
                else:
                    self.assertIn(summary["completed_pairs"], (6, 12))
                    self.assertEqual(summary["reused_pairs"], 3)
                export_source_zip(run)


if __name__ == "__main__":
    worker(*sys.argv[1:])
