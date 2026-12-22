import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from kernalagent.benchmarking.experiment import load_object, save_result
from kernalagent.benchmarking.pair import measure_pair

try:
    from kernalagent.agent.task import INCONCLUSIVE, TaskRunner
except ModuleNotFoundError as error:
    if (error.name or "").startswith("langgraph"):
        raise unittest.SkipTest("task tests require the graph extra") from error
    raise

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
BASE, CANDIDATE = "torch_builtin", "nvrtc_fused"
GOAL = "Compare Softmax latency"
FIRST = "1" * 32
SECOND = "2" * 32


def fixture_runner(root: Path, gpu_lock: Path, mode: str, *, exit_after_commit=False, hold=False):
    template = load_object(EXAMPLES / "results" / "softmax-torch-builtin.json")
    ledger = root / "fixture-calls.jsonl"

    def run(spec, output, **kwargs):
        if hold:
            print("holding GPU", flush=True)
            input()
            os._exit(84)

        def bench(config, implementation, path, *, block_size, pair_execution):
            with ledger.open("a", encoding="utf-8") as writer:
                writer.write(json.dumps([spec.pair_id, implementation]) + "\n")
            if spec.phase == "aa":
                value = 9 + pair_execution["slot"] * 2
            else:
                deltas = (8, 9) if mode == "sufficient" else (1, 7, 9)
                value = 12 if implementation == BASE else 12 - deltas[spec.round_number - 1]
            raw = {**copy.deepcopy(template), "implementation": implementation, "source": "test_fixture",
                   "latencies_ms": [value] * 50, "pair_execution": pair_execution}
            save_result(path, raw)
            return raw

        pair = measure_pair(spec, output, benchmark=bench, **kwargs)
        if exit_after_commit and spec.phase == "ab" and spec.round_number == 1:
            os._exit(83)
        return pair

    return TaskRunner(root, pair_runner=run, gpu_lock=gpu_lock, source="test_fixture")


class TaskTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.home = Path(temporary.name)
        self.root = self.home / "tasks"
        self.gpu_lock = self.home / "gpu.lock"
        (self.home / "case.json").write_bytes((EXAMPLES / "softmax.json").read_bytes())
        self.plan = self.home / "request.json"
        save_result(self.plan, {
            "baseline": BASE, "candidate": CANDIDATE, "profile": False, "rounds": 2,
            "scenarios": [{"name": "softmax", "config": "case.json"}],
        })

    def runner(self, mode="supplement"):
        return fixture_runner(self.root, self.gpu_lock, mode)

    def ledger(self):
        return [json.loads(line) for line in (self.root / "fixture-calls.jsonl").read_text().splitlines()]

    def decisions(self, run_id=FIRST):
        document = load_object(self.root / run_id / "decisions.json")
        self.assertEqual(document["source"], "test_fixture")
        return document["decisions"]

    def test_same_goal_can_supplement_or_finish(self):
        first = self.runner().start(self.plan, GOAL, 7, run_id=FIRST)
        calls = self.ledger()
        self.assertEqual(len(calls), 14)
        self.assertEqual(calls[-2:], [[f"{FIRST}/softmax/ab/{BASE}/3", BASE], [f"{FIRST}/softmax/ab/{BASE}/3", CANDIDATE]])
        self.assertEqual(first["stop_reason"], "evidence_sufficient")
        self.assertEqual(first["used_budget"], 7)
        decisions = self.decisions()
        self.assertEqual(len(decisions), 8)
        self.assertEqual(decisions[-2]["action_id"], f"{FIRST}/softmax/ab/{BASE}/3")
        self.assertEqual(len(decisions[-2]["evidence"]), 6)
        self.assertEqual(decisions[-1]["kind"], "finish")
        self.assertEqual(load_object(self.root / FIRST / "plan.json")["rounds"], 2)

        second = self.runner("sufficient").start(self.plan, GOAL, 7, run_id=SECOND)
        self.assertEqual(second["goal"], first["goal"])
        self.assertEqual(second["stop_reason"], "evidence_sufficient")
        self.assertEqual(second["remaining_budget"], 1)
        self.assertEqual(len(self.ledger()) - len(calls), 12)
        self.assertEqual(len(self.decisions(SECOND)), 7)
        self.assertEqual(self.decisions(SECOND)[-2]["action_id"], f"{SECOND}/softmax/ab/{BASE}/2")

    def test_budget_exhausted(self):
        state = self.runner().start(self.plan, GOAL, 6, run_id=FIRST)
        self.assertEqual((state["verdict"], state["stop_reason"]), (INCONCLUSIVE, "budget_exhausted"))
        self.assertEqual(state["remaining_budget"], 0)
        self.assertEqual(len(self.ledger()), 12)
        self.assertIn(INCONCLUSIVE, (self.root / FIRST / "report.md").read_text(encoding="utf-8"))

    def worker_command(self, mode):
        return [sys.executable, __file__, "worker", mode, str(self.root), str(self.gpu_lock), str(self.plan)]

    def test_new_process_recovers_commit_without_repeating_benchmark(self):
        child = subprocess.run(self.worker_command("crash"), capture_output=True, text=True, timeout=30)
        self.assertEqual(child.returncode, 83, child.stderr)
        status = self.runner().status(FIRST)
        self.assertEqual(status["used_budget"], 4)
        self.assertEqual(status["pending_action"]["action_id"], f"{FIRST}/softmax/ab/{BASE}/1")
        self.assertEqual(len(self.ledger()), 10)

        resumed = subprocess.run(self.worker_command("resume"), capture_output=True, text=True, timeout=30, check=True)
        status = json.loads(resumed.stdout)
        self.assertEqual((status["used_budget"], status["completed_pairs"]), (7, 7))
        self.assertEqual(len(self.ledger()), 14)
        self.assertEqual(sum(action["action_id"] == f"{FIRST}/softmax/ab/{BASE}/1" for action in self.decisions()), 1)
        summary = load_object(self.root / FIRST / "summary.json")
        pairs = summary["scenarios"][0]["ab"][BASE]
        self.assertEqual(pairs[0]["disposition"], "reused")
        self.assertEqual(len({pair["pair_id"] for pair in pairs}), 3)
        self.assertEqual(self.runner().resume(FIRST)["used_budget"], 7)
        self.assertEqual(len(self.ledger()), 14)

    def test_config_change_blocks_pending_action(self):
        child = subprocess.run(self.worker_command("crash"), capture_output=True, text=True, timeout=30)
        self.assertEqual(child.returncode, 83, child.stderr)
        case = self.home / "case.json"
        save_result(case, {**load_object(case), "seed": 2})
        with self.assertRaisesRegex(ValueError, "config_sha256 differs.*Start in a new run directory"):
            self.runner().resume(FIRST)
        self.assertEqual(len(self.ledger()), 10)
        self.assertEqual(self.runner().status(FIRST)["used_budget"], 4)

    def test_gpu_contention_across_task_roots_preserves_pending_action(self):
        child = subprocess.Popen(self.worker_command("hold"), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        second = fixture_runner(self.home / "second-db", self.gpu_lock, "sufficient")
        try:
            self.assertEqual(child.stdout.readline().strip(), "holding GPU")
            with self.assertRaisesRegex(RuntimeError, "another executor holds.*gpu.lock"):
                second.start(self.plan, GOAL, 6, run_id=SECOND)
            self.assertEqual(second.status(SECOND)["used_budget"], 0)
            self.assertEqual(second.status(SECOND)["pending_action"]["action_id"], f"{SECOND}/softmax/aa/{BASE}/1")
        finally:
            child.communicate("exit\n", timeout=15)
        self.assertEqual(child.returncode, 84)
        self.assertEqual(second.resume(SECOND)["used_budget"], 6)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        mode = sys.argv[2]
        root, gpu_lock, plan = map(Path, sys.argv[3:])
        runner = fixture_runner(root, gpu_lock, "supplement", exit_after_commit=mode == "crash", hold=mode == "hold")
        if mode == "resume":
            print(json.dumps(runner.resume(FIRST)))
        else:
            runner.start(plan, GOAL, 7, run_id=FIRST)
    else:
        unittest.main()
