import gzip
import json
import tempfile
import unittest
from pathlib import Path

from kernalagent.studies.calibration import timing_trace_metrics
from kernalagent.runtime.trials import measure_pairs
from kernalagent.studies.timing_study import select_block


class SourceTimingStudyTests(unittest.TestCase):
    def test_pilot_uses_only_baseline_before_selecting_lowest_threshold(self):
        with tempfile.TemporaryDirectory() as folder:
            sizes = {8: (2.0, 3.0, 2.0, 2.0), 16: (3.0, 3.2, 3.3, 3.3)}
            trials = []
            for block, samples in sizes.items():
                sequence = iter(samples)
                calls = []

                def measure(fn, inputs, settings):
                    calls.append(fn)
                    return [next(sequence)]

                result = measure_pairs(Path(folder) / str(block), "shown", {"baseline": "same"}, (), {"rounds": 2},
                                       str(block), lambda *_: None, measure=measure, compare=False)
                self.assertEqual(calls, ["same"] * 4)
                self.assertEqual([pair["phase"] for pair in result["pairs"]], ["aa", "aa"])
                trials.append({**result, "conditions": {"block_size": block}})
        self.assertEqual(select_block(trials), 16)

    def test_trace_excludes_gpu_annotation_from_host_submission(self):
        def event(name, category, start, duration):
            return {"name": name, "cat": category, "ph": "X", "ts": start, "dur": duration, "pid": 1, "tid": 1}

        events = [event("kernalagent.block", "user_annotation", 0, 18),
                  event("kernalagent.submit_block", "user_annotation", 1, 8),
                  event("kernalagent.submit_block", "gpu_user_annotation", 2, 14),
                  event("kernel_a", "kernel", 2, 3), event("kernel_b", "kernel", 10, 6)]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trace.json.gz"
            with gzip.open(path, "wt", encoding="utf-8") as file:
                json.dump({"traceEvents": events}, file)
            result = timing_trace_metrics(path)
        self.assertEqual(result["profile_submit_us_by_block"], [8])
        self.assertEqual(result["profile_gpu_by_block"], [{"kernel_count": 2, "kernel_sum_us": 9, "kernel_span_us": 14}])
