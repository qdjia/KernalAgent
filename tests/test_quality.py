import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from kernalagent.activity import attribute, read_trace
from kernalagent.model_transfer import preflight
from kernalagent.facts import INCONCLUSIVE
from kernalagent.quality import measurement_quality, qualify, resolution
from kernalagent.source_calibration import gpu_snapshot
from kernalagent.source_task import paired_statistics
from kernalagent.task import decision_actions


def pair(name, left, right, phase="aa"):
    from statistics import median
    return {"id": name, "phase": phase, "order": ["a", "a" if phase == "aa" else "b"],
            "medians_ms": [median(left), median(right)], "samples_ms": [left, right]}


class QualityTests(unittest.TestCase):
    def test_within_arm_only(self):
        stable = [1.] * 9
        for side, status in (([1, 2], "insufficient_data"), ([1] * 8 + [20], "stable"),
                             ([1] * 5 + [2] * 4, "unstable"), (list(range(1, 10)), "unstable"),
                             ([2] * 9, "unstable"), ([1, 1.1, 1] * 3, "stable")):
            with self.subTest(side=side):
                self.assertEqual(measurement_quality([pair("x", stable, side)])["status"], status)
        spike = measurement_quality([pair("x", stable, [1] * 8 + [20])])
        self.assertEqual(spike["issues"][0]["kind"], "spike")
        self.assertEqual(measurement_quality([pair(str(i), [i] * 9, [i] * 9) for i in (1, 1, 3, 3)])["status"], "unstable")
        for other, verdict in ((0.5, "候选更快"), (3, "候选更慢"), (1.01, INCONCLUSIVE)):
            ab = pair("ab", stable, [other] * 9, "ab")
            ab["order"] = ["baseline", "candidate"]
            aa = pair("aa", stable, [1.02] * 9)
            self.assertEqual(paired_statistics([aa, ab], quality=True)["verdict"], verdict)

    def test_unstable_blocks_even_apparent_gain(self):
        from kernalagent.source_search import score
        row = qualify({"verdict": "候选更快", "speedup": 4, "rounds": 2}, [pair("x", [1]*9, [3]*9)])
        self.assertEqual(score({"x": {"passed": True}}, {"x": row}), (None, "measurement_unstable"))
        finish, = decision_actions({"run_id": "p", "scenarios": [{"name": "x"}]}, Path(), {"x": {"a": row}}, [], 1)
        self.assertEqual(finish["parameters"]["stop_reason"], "measurement_unreliable")
        self.assertEqual(row["verdict"], INCONCLUSIVE)
        from kernalagent.decision import DecisionContext, decide

        row.update(candidate="b", median_delta_ms=3, threshold_ms=.1, median_speedup=4)
        refs = {i: {"scenario": "x", "comparison": "a", "phase": phase, "correctness_passed": True}
                for i, phase in enumerate(["aa", "ab", "ab"])}
        context = DecisionContext("Measure", 1, {"x": {"a": row}}, (finish,), refs)
        backend = Mock()
        action, log = decide(context, {"mode": "adaptive"}, backend, None, 1, default=finish)
        self.assertEqual(action["kind"], "finish")
        self.assertEqual(log["facts"]["x/a/quality/2"]["value"], "unstable")
        backend.complete.assert_not_called()

    def test_resolution_is_conditional(self):
        stable = {"status": "stable"}
        known = resolution(stable, .1, stage_ms=100, local_ms=1, speedup=2, isolated=True)
        self.assertEqual(known["estimated_saving_ms"], .5)
        self.assertAlmostEqual(known["estimated_total_speedup"], 100 / 99.5)
        self.assertEqual(resolution(stable, 2, stage_ms=100, local_ms=1, speedup=2, isolated=True)["reason"], "limited_exploration")
        self.assertEqual(resolution(stable, 8, stage_ms=100, local_ms=1, isolated=True)["action"], "stop")
        for extra in ({}, {"local_ms": 1, "stage_ms": 100, "speedup": 2}):
            choice = resolution(stable, 8, **extra)
            self.assertEqual(choice["action"], "continue")
            self.assertIsNone(choice["estimated_saving_ms"])

    def test_recalibration_and_resumption_are_bounded(self):
        plan = {"pilot": {"attempts": 2, "pairs": 2, "local_samples": 1}, "stage_settings": {"samples": 9},
                "bound": {"decode": {"archived_local_speedup": 2}}}
        for shift, expected in ((4, ["recalibrate", "stop"]), (1.1, ["stop"])):
            with self.subTest(shift=shift), tempfile.TemporaryDirectory() as temp:
                sample = Mock(side_effect=lambda key: {**pair(key, [1.]*9, [shift]*9), "order": ["baseline"]*2,
                                                       "wall_ms": 20, "warmup_ms": 5, "local_ms": [.01]})
                result = preflight(Path(temp), plan, "context", sample)
                self.assertEqual([row["action"] for row in result], expected)
                self.assertEqual(result, preflight(Path(temp), plan, "context", sample))
                self.assertEqual(result, preflight(Path(temp), plan, "context"))
                self.assertEqual(sample.call_count, len(expected) * 2)

    def test_missing_telemetry_does_not_block(self):
        with patch("kernalagent.source_calibration.subprocess.check_output", side_effect=FileNotFoundError("absent")):
            self.assertIn("unavailable", gpu_snapshot())


class ActivityTests(unittest.TestCase):
    def test_real_dispatch_trace_when_cuda_is_installed(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch required")
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        from kernalagent.source_runtime import profile_entry

        def operation(x):
            return (x * x + x).clone()

        x = torch.ones(1024, device="cuda")
        operation(x)
        with tempfile.TemporaryDirectory() as parent:
            counts = []
            for name in ("ascii", "中文", "with spaces", "中文 mixed"):
                directory = Path(parent) / name
                directory.mkdir()
                with self.subTest(name=name), patch.object(tempfile, "tempdir", str(directory)):
                    self.assertEqual(Path(tempfile.gettempdir()), directory)
                    result = profile_entry(operation, Path(__file__), (x,), execution=True)
                    self.assertTrue(result["rows"])
                    self.assertTrue(all(row["cpu_us"] > 0 and row["calls"] == 3 for row in result["rows"]))
                    counts.append(result["execution"]["kernel_count"])
                    if result["limitation"]:
                        self.assertTrue(all(row["cuda_us"] is None for row in result["rows"]))
                    else:
                        self.assertEqual(sum(row["kernel_count"] for row in result["rows"]), counts[-1])
                        self.assertGreaterEqual(counts[-1], 6)
                        self.assertEqual(sorted(i for row in result["rows"] for i in row["activity_ids"]),
                                         list(range(len(result["activities"]))))
            self.assertEqual(len(set(counts)), 1)

    def test_kineto_export_is_isolated_and_missing_trace_is_explicit(self):
        paths = []

        def export(path):
            target = Path(path).resolve()
            paths.append(target)
            if len(paths) < 3:
                target.write_bytes(b'{"traceEvents":[]}')

        trace = Mock()
        trace.export_chrome_trace.side_effect = export
        for _ in range(2):
            self.assertIn("No CUDA", read_trace(trace, set())["limitation"])
        with self.assertRaisesRegex(RuntimeError, "Kineto did not produce"):
            read_trace(trace, set())
        self.assertEqual(len(set(paths)), 3)
        self.assertTrue(all(not p.parent.exists() for p in paths))


    def test_cpu_only_capture_on_profiler_startup_failure(self):
        from contextlib import nullcontext
        from types import SimpleNamespace
        from kernalagent.activity import capture_trace
        profiler = SimpleNamespace(ProfilerActivity=SimpleNamespace(CPU=1, CUDA=2),
                                   profile=Mock(side_effect=[OSError("disabled"), nullcontext("cpu")]))
        fake = SimpleNamespace(profiler=profiler, cuda=SimpleNamespace(is_available=lambda: True))
        with patch.dict("sys.modules", torch=fake), capture_trace() as (trace, reason):
            self.assertEqual(trace, "cpu")
            self.assertIn("disabled", reason)

    def test_same_name_duplicate_nested_memory_and_overlap(self):
        def e(cat, start, dur, name="target", link=1):
            return {"cat": cat, "ph": "X", "ts": start, "dur": dur, "pid": 0, "tid": 2, "name": name,
                    "args": {"External id": link}}

        events = [e("user_annotation", 0, 10), e("user_annotation", 1, 8, link=2),
                  e("cpu_op", 2, 3, "aten::mul", 3), e("gpu_user_annotation", 10, 100),
                  e("user_annotation", 11, 8, link=4)]
        self.assertIsNone(attribute(events, {"target"})["scopes"]["target"]["cuda_us"])
        events.append(e("gpu_memcpy", 50, 2, link=3))
        self.assertEqual(attribute(events, {"target"})["scopes"]["target"]["kernel_count"], 0)
        events += [e("kernel", 51, 4, link=3), e("gpu_memset", 53, 2, link=4)]
        row = attribute(events, {"target"})["scopes"]["target"]
        self.assertEqual((row["cpu_us"], row["cpu_self_us"], row["calls"]), (18, 15, 3))
        self.assertEqual((row["kernel_count"], row["copy_count"], row["set_count"]), (1, 1, 1))
        self.assertEqual((row["cuda_us"], row["gpu_span_us"]), (8, 5))
        events.append(e("kernel", 61, 1, link=9))
        self.assertIsNone(attribute(events, {"target"})["scopes"]["target"]["kernel_us"])
