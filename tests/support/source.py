import json
import tempfile
from unittest.mock import patch
from uuid import uuid4
from kernelagent.runtime import trials as source_task
from kernelagent.workbench.service import Workbench


from kernelagent.analysis.inference import infer, resolve


def solve(source, constraints=None):
    return infer(source, resolve(source).name, constraints or {})["args"]


def stable_timer(fn, inputs, settings):
    return [1.0 if fn.__code__.co_filename.endswith("candidate.py") else 2.0] * settings["samples"]


def frozen_profiler():
    """Hold visible profiler evidence fixed while varying one experimental input."""
    original = source_task.profile_entry
    saved = None

    def profile(*args, **kwargs):
        nonlocal saved
        if saved is None:
            saved = original(*args, **kwargs)
        return saved

    return profile


class SourceFixture:
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.service = Workbench(tmp.name)

    def submit(self, source, mode="rules", **kwargs):
        uid = uuid4().hex
        with patch("kernelagent.workbench.service.subprocess.Popen"):
            job = self.service.submit_source(uid, "operator.py", source, None, None, "test", mode, **kwargs)
        folder = self.service.job_dir(uid)
        return self.service.run_dir(uid), job, folder / "source.py", folder / "inputs.json"

    def expert(self, source, settings, **options):
        uid = uuid4().hex
        with patch("kernelagent.workbench.service.subprocess.Popen"):
            job = self.service.submit_source(uid, "op.py", source, json.dumps(settings), "compute", "test",
                                             search="feedback", **options)
        folder = self.service.job_dir(uid)
        return self.service.run_dir(uid), job, folder / "source.py", folder / "inputs.json"
