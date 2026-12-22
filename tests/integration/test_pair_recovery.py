import hashlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kernelagent.benchmarking.experiment import load_object, save_result
from kernelagent.benchmarking.pair import PairSpec, measure_pair
from kernelagent.benchmarking.rounds import resume_experiment, run_experiment

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
BASELINE, CANDIDATE = "torch_builtin", "torch_eager"


class Interrupted(BaseException):
    pass


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        config = EXAMPLES / "softmax.json"
        self.spec = PairSpec(
            "some-run", "synthetic", "ab", BASELINE, 1, config,
            hashlib.sha256(config.read_bytes()).hexdigest(), None, (BASELINE, CANDIDATE), 1,
        )
        self.template = load_object(EXAMPLES / "results" / "softmax-torch-builtin.json")
        self.calls = []
        self.interrupt_after = None

    def bench(self, config, implementation, output, *, block_size, pair_execution):
        self.calls.append(implementation)
        result = {**self.template, "implementation": implementation, "pair_execution": pair_execution}
        save_result(output, result)
        if len(self.calls) == self.interrupt_after:
            raise Interrupted()
        return result

    def pair(self):
        return measure_pair(self.spec, self.root, benchmark=self.bench)

    def test_completed_pair_reuse(self):
        original = self.pair()
        reused = self.pair()
        self.assertEqual(self.calls, [BASELINE, CANDIDATE])
        self.assertEqual(original["pair_id"], "some-run/synthetic/ab/torch_builtin/1")
        self.assertEqual(reused["disposition"], "reused")
        self.assertEqual(reused["runs"], original["runs"])
        self.assertEqual([run["slot"] for run in reused["runs"]], [1, 2])

    def test_half_pair_is_remeasured_in_order(self):
        self.interrupt_after = 1
        with self.assertRaises(Interrupted):
            self.pair()
        pair = self.pair()
        self.assertEqual(self.calls, [BASELINE, BASELINE, CANDIDATE])
        self.assertEqual(pair["attempt"], 2)
        self.assertEqual(pair["disposition"], "measured")
        attempts = pair["completion"].parent / "attempts"
        self.assertEqual(len(list((attempts / "000001").glob("1-*.json"))), 1)
        self.assertEqual(len(list((attempts / "000001").glob("2-*.json"))), 0)

    def test_two_slots_written_before_commit_can_be_recovered(self):
        with patch("kernelagent.benchmarking.pair.commit_pair", side_effect=Interrupted):
            with self.assertRaises(Interrupted):
                self.pair()
        pair = self.pair()
        self.assertEqual(self.calls, [BASELINE, CANDIDATE])
        self.assertEqual(pair["attempt"], 1)
        self.assertEqual(pair["disposition"], "recovered")
        self.assertEqual(len(load_object(pair["completion"])["artifacts"]), 2)

    def test_modified_artifact_is_not_blessed_again(self):
        original = self.pair()
        artifact = original["runs"][0]["file"]
        changed = load_object(artifact)
        changed["latencies_ms"][0] *= 2
        save_result(artifact, changed)
        resumed = self.pair()
        self.assertEqual(self.calls, [BASELINE, CANDIDATE] * 2)
        self.assertEqual(resumed["attempt"], 2)
        self.assertEqual(load_object(artifact), changed)

    def test_incomplete_commit_cannot_combine_slots_from_different_attempts(self):
        self.interrupt_after = 1
        with self.assertRaises(Interrupted):
            self.pair()
        self.interrupt_after = 3
        with self.assertRaises(Interrupted):
            self.pair()
        attempts = self.root / "synthetic" / "ab" / BASELINE / "1" / "attempts"
        first = f"1-{BASELINE}.json"
        (attempts / "000002" / first).write_bytes((attempts / "000001" / first).read_bytes())
        pair = self.pair()
        self.assertEqual(self.calls, [BASELINE, BASELINE, CANDIDATE, BASELINE, CANDIDATE])
        self.assertEqual(pair["attempt"], 3)

    def test_process_exit_releases_pair_lock(self):
        directory = self.root / "synthetic" / "ab" / BASELINE / "1"
        command = [sys.executable, "-c", (
            "from pathlib import Path; from kernelagent.benchmarking.pair import execution_lock; import sys\n"
            "with execution_lock(Path(sys.argv[1])):\n"
            "    print('locked', flush=True)\n"
            "    sys.stdin.readline()\n"
        ), str(directory / "pair.lock")]
        child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        try:
            self.assertEqual(child.stdout.readline().strip(), "locked")
            with self.assertRaisesRegex(RuntimeError, "another executor"):
                self.pair()
            self.assertEqual(self.calls, [])
        finally:
            child.kill()
            child.communicate(timeout=10)
        self.assertEqual(self.pair()["disposition"], "measured")
        self.assertEqual(self.calls, [BASELINE, CANDIDATE])

    def test_changed_recorded_input_refuses_resume(self):
        for name in ("config.json", "logits.json"):
            (self.root / name).write_bytes((EXAMPLES / "resnet18" / name).read_bytes())
        plan = self.plan("config.json")
        output = self.root / "run"
        with patch("kernelagent.benchmarking.rounds.bench", side_effect=Interrupted):
            with self.assertRaises(Interrupted):
                run_experiment(plan, self.root, output)
        logits = load_object(self.root / "logits.json")
        logits["values"][0] += 0.25
        save_result(self.root / "logits.json", logits)
        with patch("kernelagent.benchmarking.rounds.bench") as benchmark:
            with self.assertRaisesRegex(ValueError, "input_sha256.*Start in a new run directory"):
                resume_experiment(output)
            benchmark.assert_not_called()

    def plan(self, config: str) -> dict:
        return {
            "baseline": BASELINE, "candidate": CANDIDATE, "rounds": 2, "profile": False,
            "scenarios": [{"name": "synthetic", "config": config}],
        }

    def test_experiment_resume_reuses_complete_rounds_and_deduplicates_report(self):
        output = self.root / "run"
        self.interrupt_after = 11
        with patch("kernelagent.benchmarking.rounds.bench", side_effect=self.bench):
            with self.assertRaises(Interrupted):
                run_experiment(self.plan(str(self.spec.config)), self.root, output)
            self.assertEqual(self.calls, [BASELINE, BASELINE, CANDIDATE, CANDIDATE] * 2 + [BASELINE, CANDIDATE, CANDIDATE])
            report = resume_experiment(output)
            self.assertEqual(self.calls[11:], [CANDIDATE, BASELINE])
            resume_experiment(output)
            self.assertEqual(len(self.calls), 13)

        summary = load_object(output / "summary.json")["scenarios"][0]
        aa, ab = summary["aa"], summary["ab"][BASELINE]
        self.assertEqual({name: len(pairs) for name, pairs in aa.items()}, {BASELINE: 2, CANDIDATE: 2})
        self.assertEqual([pair["order"] for pair in ab], [[BASELINE, CANDIDATE], [CANDIDATE, BASELINE]])
        self.assertEqual([pair["attempt"] for pair in ab], [1, 2])
        contents = report.read_text(encoding="utf-8")
        pairs = [*aa[BASELINE], *aa[CANDIDATE], *ab]
        self.assertEqual(len({pair["pair_id"] for pair in pairs}), 6)
        for pair in pairs:
            self.assertEqual(contents.count(pair["completion"]), 1)

    def test_saved_plan_edits_are_rejected(self):
        output = self.root / "run"
        with patch("kernelagent.benchmarking.rounds.bench", side_effect=Interrupted):
            with self.assertRaises(Interrupted):
                run_experiment(self.plan(str(self.spec.config)), self.root, output)
        plan = load_object(output / "plan.json")
        plan["rounds"] += 1
        save_result(output / "plan.json", plan)
        with self.assertRaisesRegex(ValueError, "saved plan fingerprint differs.*Start in a new run directory"):
            resume_experiment(output)

    def test_changed_configuration_reports_saved_and_current_fingerprints(self):
        config = self.root / "config.json"
        config.write_bytes(self.spec.config.read_bytes())
        output = self.root / "run"
        with patch("kernelagent.benchmarking.rounds.bench", side_effect=Interrupted):
            with self.assertRaises(Interrupted):
                run_experiment(self.plan(config.name), self.root, output)
        changed = load_object(config)
        changed["seed"] += 1
        save_result(config, changed)
        current = hashlib.sha256(config.read_bytes()).hexdigest()
        with patch("kernelagent.benchmarking.rounds.bench") as benchmark:
            with self.assertRaisesRegex(ValueError, f"config_sha256.*{self.spec.config_sha256}.*{current}.*new run directory"):
                resume_experiment(output)
            benchmark.assert_not_called()

    def test_resume_preserves_reported_profile_failure(self):
        def capture(config, implementation, output, *, block_size):
            save_result(output / "capture.json", {
                "status": "pending_acceptance", "error": "test profile failure", "diagnostics": [],
                "implementation": implementation, "config_sha256": self.spec.config_sha256,
            })
            raise RuntimeError("test profile failure")

        output = self.root / "run"
        plan = {**self.plan(str(self.spec.config)), "profile": True}
        with patch("kernelagent.benchmarking.rounds.bench", side_effect=self.bench), patch(
            "kernelagent.benchmarking.profiler.collect", side_effect=capture,
        ) as collector:
            run_experiment(plan, self.root, output)
            resume_experiment(output)
            self.assertEqual(collector.call_count, 2)
            self.assertEqual(len(self.calls), 12)
        measured = load_object(output / "summary.json")["scenarios"][0]["profile"]
        self.assertEqual(measured[BASELINE]["status"], "pending_acceptance")
