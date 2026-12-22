import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kernalagent.benchmarking.compare import comparable_runs, read_run
from kernalagent.benchmarking.experiment import BLOCK_TIMING_METHOD, save_result
from kernalagent.benchmarking.rounds import evaluate, load_plan, run_scenario, validate_plan

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
LEGACY_BASELINE = EXAMPLES / "results" / "softmax-torch-builtin.json"
LEGACY_EAGER = EXAMPLES / "results" / "softmax-torch-eager.json"


class PlanTests(unittest.TestCase):
    def test_unknown_implementation(self):
        plan = load_plan(EXAMPLES / "softmax-experiment.json", candidate="unknown_impl")
        with self.assertRaisesRegex(ValueError, "unknown_impl"):
            validate_plan(plan, EXAMPLES)

    def test_explicit_profile_override_is_preserved(self):
        for profile in (True, False):
            plan = load_plan(EXAMPLES / "softmax-experiment.json", profile=profile)
            self.assertIs(validate_plan(plan, EXAMPLES)["profile"], profile)


class ResultTests(unittest.TestCase):
    def setUp(self):
        self.result = json.loads(LEGACY_BASELINE.read_text(encoding="utf-8"))
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def test_legacy_results_remain_readable(self):
        baseline, eager = comparable_runs(LEGACY_BASELINE, LEGACY_EAGER)
        self.assertEqual((baseline.implementation, eager.implementation), ("torch_builtin", "torch_eager"))
        self.assertEqual(len(baseline.latencies_ms), 50)

    def test_mismatched_config_and_timing(self):
        modified = self.directory / "modified.json"
        different_seed = copy.deepcopy(self.result)
        different_seed["conditions"]["config"]["seed"] += 1
        save_result(modified, different_seed)
        with self.assertRaisesRegex(ValueError, "experimental conditions differ"):
            comparable_runs(LEGACY_BASELINE, modified)

        self.result["conditions"].update(timing_method=BLOCK_TIMING_METHOD, calls_per_sample=8)
        self.result["block_elapsed_ms"] = [value * 8 for value in self.result["latencies_ms"]]
        save_result(modified, self.result)
        self.assertEqual(read_run(modified).conditions["calls_per_sample"], 8)
        with self.assertRaisesRegex(ValueError, "experimental conditions differ"):
            comparable_runs(LEGACY_BASELINE, modified)
        self.result["block_elapsed_ms"].pop()
        save_result(modified, self.result)
        with self.assertRaisesRegex(ValueError, "block_elapsed_ms"):
            read_run(modified)

    def test_aa_precedes_alternating_ab(self):
        order = []

        def bench_stub(config, implementation, output, *, block_size, pair_execution):
            order.append(implementation)
            result = {**self.result, "implementation": implementation, "pair_execution": pair_execution}
            save_result(output, result)
            return result

        plan = validate_plan({
            "baseline": "torch_builtin", "candidate": "nvrtc_fused", "rounds": 2, "profile": False,
            "scenarios": [{"name": "test", "config": "softmax.json"}],
        }, EXAMPLES)
        plan["run_id"] = "test-run"
        with patch("kernalagent.benchmarking.rounds.bench", side_effect=bench_stub):
            result = run_scenario(plan, plan["scenarios"][0], self.directory / "test")
        a, b = plan["baseline"], plan["candidate"]
        self.assertEqual(order, [a, a, b, b] * 2 + [a, b, b, a])
        self.assertEqual(result["comparisons"][a]["verdict"], "当前数据不足以确认收益")
        self.assertEqual(evaluate([0.001, 0.002], 0.002), "当前数据不足以确认收益")
        self.assertEqual(evaluate([0.004, 0.004], 0.002), "候选更快")


if __name__ == "__main__":
    unittest.main()
