"""Test subprocess that exits after a pair commit, before progress acknowledges it."""

import os
import sys
from pathlib import Path
from unittest.mock import patch

from kernelagent.runtime import trials as source_task
from kernelagent.workbench.worker import run


def interrupt_after_commit(path, identity, produce):
    result, reused = cached(path, identity, produce)
    if path.parent.name == "pairs" and not reused:
        os._exit(91)
    return result, reused


cached = source_task.cached

if __name__ == "__main__":
    with patch.object(source_task, "cached", side_effect=interrupt_after_commit):
        if sys.argv[1] == "fixture":
            source_task.measure_pairs(Path(sys.argv[2]), "case", {"baseline": 2, "candidate": 1}, (),
                                      {"rounds": 2}, "fixture", lambda *_: None,
                                      measure=lambda value, *_: [float(value)])
        else:
            run(*sys.argv[1:])
