import io
import json
import subprocess
import sys
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from itertools import count
from kernelagent import main
from pathlib import Path
from time import sleep
from unittest.mock import patch
from kernelagent.runtime import inductor as engine, trials as source_task


@contextmanager
def synthetic_clock():
    # Simulated CUDA samples and enclosing task costs need the same time base.
    tick = count(1).__next__
    with (patch.object(source_task, "perf_counter", tick), patch("kernelagent.agent.runner.perf_counter", tick),
          patch("kernelagent.agent.search.perf_counter", tick)):
        yield


def synthetic_samples(ms, settings, *, observe=None, **kwargs):
    if observe:
        block = ms * settings["block_size"]
        for _ in range(settings["samples"]):
            observe(block, block * 900, block * 1001)
    return [ms] * settings["samples"]


def cli_reply(action, reply, *args):
    def run(cmd, **kwargs):
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, int):
            return subprocess.CompletedProcess(cmd, reply)
        Path(cmd[-1]).write_bytes(reply if isinstance(reply, bytes) else json.dumps(reply).encode())
        return subprocess.CompletedProcess(cmd, 0)

    out, err = io.StringIO(), io.StringIO()
    with (patch.object(subprocess, "run", run), patch.object(sys, "argv", ["ka", "optimize", action, *args]),
          redirect_stdout(out), redirect_stderr(err)):
        status = main()
    return status, json.loads(out.getvalue()), err.getvalue()


class Simulated:
    """Counters and costs for orchestration tests, deliberately bypasses torch.compile."""

    def __init__(self, fn):
        self.operation = fn
        self.graphs = 1
        self.calls = 0

    def fn(self, *args):
        self.calls += 1
        return self.operation(*args)


def simulated(base, candidate, inputs, settings, identity):
    # Keep Visible costs fixed across hidden seeds and inside Final's real wall clock.
    elapsed_ms = 6
    sleep(elapsed_ms / 1000)
    check = source_task.check_candidate(base, candidate, inputs, settings, first=candidate)
    check["execution"] = dict(identity=identity, graphs=1, calls=engine.validation_calls(check), kernels=1, actual="inductor",
                              wrapper_ms=1, first_ms=4, elapsed_ms=elapsed_ms, cache_hits=[False])
    return check, Simulated(candidate)
