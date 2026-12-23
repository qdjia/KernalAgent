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

from kernelagent.agent.runner import run_source
from kernelagent.benchmarking.experiment import load_object
from kernelagent.evidence.archive import export_source_zip
from kernelagent.optimization.fusion import emit, lower
from kernelagent.runtime import trials
from kernelagent.runtime.inputs import load_entry
from kernelagent.runtime.triton import Direct
from kernelagent.workbench.service import Workbench
from tests.gpu import isolated_profile


def worker(root, uid, stage):
    service = Workbench(root)
    job = service.read_job(uid)
    folder = service.job_dir(uid)
    args = service.run_dir(uid), job, folder / "source.py", folder / "inputs.json"
    write = trials.save_result

    def interrupt(path, data):
        write(path, data)
        if path.stem == stage:
            raise InterruptedError

    if stage in ("visible-aa-candidate-1", "check-visible"):
        with patch.object(trials, "save_result", interrupt):
            try:
                run_source(*args)
            except InterruptedError:
                return
            raise AssertionError(f"expected a real committed stage: {stage}")
    initialize = Direct.__init__

    def faulty(self, fn, name):
        initialize(self, fn, name)
        launch = fn.__globals__["_launch"]
        fn.__globals__["_launch"] = lambda *args: launch(*args) + 1

    with patch.object(Direct, "__init__", faulty if stage == "fault" else initialize):
        run_source(*args)


@unittest.skipUnless(torch.cuda.is_available() and find_spec("triton"), "CUDA and Triton required")
class FusionTests(unittest.TestCase):
    @isolated_profile
    def test_entry_and_argument_namespace(self):
        from kernelagent.runtime.inputs import profile_entry

        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            path = Path(tmp) / "op.py"
            inputs = (torch.randn(513, device="cuda"), torch.randn(513, device="cuda"))
            for name in ("any", "zip", "torch", "triton", "tl", "libdevice", "_launch", "_prepare", "ValueError"):
                source = f"def {name}(_launch, tl): return (_launch.sigmoid() * _launch + tl) * 0.5\n"
                path.write_text(source)
                base = load_entry(source, path, name)
                if name == "any":
                    graph = profile_entry(base, path, inputs, graph=True)["graph"]
                with self.subTest(name=name):
                    program = lower(source, name, graph)
                    code = emit(program)
                    self.assertEqual(emit(program), code)
                    output = Path(tmp) / f"{name}.py"
                    output.write_text(code)
                    fn = load_entry(code, output, name, kernel=f"test_{name}")
                    for n in (513, 17):
                        a, b = (v[:n].clone() for v in inputs)
                        expected = base(a, b)
                        result = fn(_launch=a, tl=b)
                        torch.testing.assert_close(result, expected)
                        self.assertNotIn(result.data_ptr(), (a.data_ptr(), b.data_ptr()))
                        self.assertTrue(torch.equal(a, inputs[0][:n]) and torch.equal(b, inputs[1][:n]))

    def test_committed_launches_and_persistent_restart_veto(self):
        def scene(name, seed):
            return dict(name=name, seed=seed, args=[dict(shape=[257, 129], dtype="float32", device="cuda")])

        source = "import torch\ndef mix(t): return t.sigmoid() * t + 0.125\n"
        spec = dict(scenarios=[scene("visible", 7), scene("selection", 11)], final=scene("final", 13),
                    warmup=2, samples=5, block_size=2, rounds=2)
        for backend, stage, boundary in (("auto", "resume", "visible-aa-candidate-1"),
                                         ("triton", "fault", "visible-aa-candidate-1"),
                                         ("triton", "resume", "check-visible")):
            with self.subTest(backend=backend, boundary=boundary), tempfile.TemporaryDirectory() as root:
                uid = uuid4().hex
                service = Workbench(root)
                with patch("kernelagent.workbench.service.subprocess.Popen"):
                    service.submit_source(uid, "op.py", source, json.dumps(spec), "mix", "test", backend=backend,
                                          max_candidates=1, compile_budget=1)
                cmd = [sys.executable, "-m", "tests.gpu.test_fusion", root, uid]
                subprocess.run([*cmd, boundary], check=True)
                run = service.run_dir(uid)
                committed = next(run.rglob(f"{boundary}.json"))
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
                    self.assertEqual(summary["reused_pairs"], 0 if boundary == "check-visible" else 3)
                export_source_zip(run)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        unittest.main()
    else:
        worker(*sys.argv[1:])
