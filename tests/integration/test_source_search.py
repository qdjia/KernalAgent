import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kernelagent.runtime import trials as source_task
from kernelagent.agent.decision import CallJournal
from kernelagent.benchmarking.experiment import load_object
from kernelagent.agent.model_api import ModelReply, model_settings
from kernelagent.optimization.rules import find_rewrites
from kernelagent.agent.search import next_turn, review_podium, score, search, search_limits
from kernelagent.runtime.trials import measure_pairs
from kernelagent.optimization.catalog import discover_candidates

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "source"
LIMITS = {"max_candidates": 2, "pair_budget": 12, "pairs_per_candidate": 6}


def catalog():
    source = (EXAMPLES / "competing_softmax.py").read_text(encoding="utf-8")
    cases = load_object(EXAMPLES / "competing_softmax.json")["scenarios"]
    profiles = []
    for index, case in enumerate(cases):
        name = case["name"]
        profiles.append({"name": name, "rows": [
            {"id": f"{name}/op-1", "operator": "aten.exp", "line": 6, "cuda_us": (9, 1)[index]},
            {"id": f"{name}/op-2", "operator": "aten.exp", "line": 10, "cuda_us": (2, 7)[index]},
        ]})
    return discover_candidates(find_rewrites(source, "competing_softmax"), profiles, source, "competing_softmax", cases)


class Ordering:
    source = "scripted_test"

    def __init__(self, fault=None):
        self.fault = fault

    def complete(self, role, settings, prompt, payload):
        if self.fault == "timeout":
            raise TimeoutError
        chosen = payload["candidates"][-1]
        reply = {"candidate_id": "illegal" if self.fault else chosen["id"], "evidence": [chosen["top_hotspots"][0]["id"]]}
        return ModelReply(json.dumps(reply), {})


def fixture(root, mode, values, limits=LIMITS, fault=None, candidates=None):
    attempts = []

    def attempt(folder, candidate, update):
        key = candidate["id"]
        attempts.append(key)
        value = values[key]
        correct = {"case": {"passed": value is not None}}
        timings = {}
        if value is not None:
            def measure(value, *_):
                with (root / "calls.txt").open("a", encoding="utf-8") as logged:
                    logged.write(f"{key} {value}\n")
                return [float(value)] * 5

            timings["case"] = measure_pairs(folder, "case", {"baseline": 3, "candidate": value}, (), {"rounds": 2}, key,
                                             lambda *_: None, measure=measure, binding={"candidate_id": key})
        result, outcome = score(correct, timings)
        return {"candidate_id": key, "correctness": correct, "measurements": timings, "score": result, "outcome": outcome}

    journal = CallJournal(root / "api.sqlite3", "fixture")
    settings = model_settings(mode, planner_model="test", timeout=1)
    result = search(root, catalog() if candidates is None else candidates, limits, settings, "test", "stable", journal, attempt,
                    lambda *_: None, backend=Ordering(fault))
    return result, attempts, journal.records()


class SourceSearchTests(unittest.TestCase):
    def test_reservation_uses_both_remaining_budgets(self):
        for order, limit, pairs, tried, expected in (
            ("aPb", 2, 12, "", "ab"), ("aPb", 2, 12, "a", "P"), ("aPb", 2, 12, "b", "P"),
            ("aPbc", 2, 12, "c", "P"), ("aPbc", 3, 18, "c", "ab"), ("aPbc", 3, 18, "cb", "P"),
            ("aPbc", 3, 18, "aP", "bc"), ("aP", 1, 12, "", "P"), ("PQ", 2, 12, "P", "Q"),
            ("ab", 2, 12, "", "ab"), ("aPb", 2, 6, "", "P"), ("aPb", 2, 5, "", "pair_budget"),
            ("aPb", 2, 12, "bP", "candidate_limit"),
        ):
            with self.subTest(order=order, limit=limit, pairs=pairs, tried=tried):
                pool = {"generation": "graph-v1", "mixed": not order.isupper() and not order.islower(),
                        "eligible": [{"id": c, "origin": "model_generation" if c.isupper() else "local_generation"}
                                     for c in order]}
                attempts = [{"candidate_id": c, "outcome": "within_noise", "measurements": {"v": {"pairs": [0] * 6}}}
                            for c in tried]
                limits = dict(LIMITS, max_candidates=limit, pair_budget=pairs)
                options, model, left, stop = next_turn(pool, attempts, limits, "P" in order)
                self.assertEqual(stop or "".join(row["id"] for row in options), expected)
                self.assertEqual(model, expected.isupper())
                self.assertEqual(left, pairs - len(tried) * 6)

        local = [{"id": key, "origin": "local_generation"} for key in ("a", "b")]
        pool = {"mixed": True, "eligible": [*local, {"id": "P", "origin": "model_generation"}]}
        unstable = {"candidate_id": "a", "outcome": "measurement_unstable", "measurements": {}}
        self.assertEqual(next_turn(pool, [unstable], LIMITS, True)[-1], "measurement_unstable")
        for outcome in ("keep_original", "proposal_rejected"):
            trial = {"candidate_id": "P", "outcome": outcome, "measurements": {}}
            self.assertEqual(next_turn(pool, [trial], LIMITS, True)[0], local)

    def test_two_hotspots_reverse_between_input_scenarios(self):
        first, second = catalog()["eligible"]
        self.assertEqual([first["id"], second["id"]], ["softmax:L5", "softmax:L9"])
        self.assertEqual(first["lines"], [5, 7])
        self.assertEqual(second["lines"], [9, 11])
        self.assertGreater(first["cuda_us_by_case"]["primary_large"], second["cuda_us_by_case"]["primary_large"])
        self.assertLess(first["cuda_us_by_case"]["secondary_large"], second["cuda_us_by_case"]["secondary_large"])

    def test_first_candidate_correctness_or_noise_failure_continues(self):
        for value, outcome, remaining in ((None, "correctness_failed", 6), (3, "within_noise", 0), (4, "regression", 0)):
            with self.subTest(outcome=outcome), tempfile.TemporaryDirectory() as path:
                root = Path(path)
                result, attempts, calls = fixture(root, "planner", {"softmax:L5": 1, "softmax:L9": value})
                self.assertEqual(attempts, ["softmax:L9", "softmax:L5"])
                self.assertEqual([row["outcome"] for row in result["attempts"]], [outcome, "passed"])
                self.assertEqual(result["selected"], "softmax:L5")
                self.assertEqual(result["remaining_budget"], remaining)
                self.assertEqual(len(calls), 1)
                self.assertTrue(result["choices"][0]["changed_order"])
                self.assertEqual(result["choices"][1]["reason"], "only_legal_candidate")
                if value is None:
                    self.assertNotIn("softmax:L9", (root / "calls.txt").read_text())

    def test_fast_path_budget_and_model_fallbacks(self):
        values = {"softmax:L5": 2, "softmax:L9": 1}
        cases = catalog()
        for candidates, budget, stop, expected_attempts in ((cases, 0, "pair_budget", []),
                ({**cases, "eligible": []}, 12, "no_eligible_candidate", []),
                ({**cases, "eligible": cases["eligible"][:1]}, 12, "all_candidates_attempted", ["softmax:L5"])):
            with tempfile.TemporaryDirectory() as path:
                result, attempts, calls = fixture(Path(path), "adaptive", values, {**LIMITS, "pair_budget": budget}, candidates=candidates)
                self.assertEqual((result["stop"], attempts, calls), (stop, expected_attempts, []))
        for fault, reason in (("illegal", "invalid_output"), ("timeout", "timeout")):
            with tempfile.TemporaryDirectory() as path:
                result, attempts, calls = fixture(Path(path), "planner", values, {**LIMITS, "pair_budget": 6}, fault=fault)
                self.assertEqual((result["stop"], attempts), ("pair_budget", ["softmax:L5"]))
                self.assertEqual(calls[0]["reason"], reason)
        self.assertEqual(search_limits({"scenarios": [1], "rounds": 2}, 2, None)["pair_budget"], 12)

    def test_process_resume_reuses_candidate_choice_and_committed_samples(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            child = subprocess.run([sys.executable, __file__, "crash", path], capture_output=True, timeout=20)
            self.assertEqual(child.returncode, 91, child.stderr)
            pair = next(root.glob("trials/01/pairs/*.json"))
            before = pair.read_bytes()
            self.assertEqual(len((root / "calls.txt").read_text().splitlines()), 2)
            result, attempts, calls = fixture(root, "planner", {"softmax:L5": 2, "softmax:L9": 1})
            self.assertEqual(attempts, ["softmax:L9", "softmax:L5"])
            self.assertEqual((result["selected"], result["remaining_budget"], len(calls)), ("softmax:L9", 0, 1))
            self.assertEqual(len((root / "calls.txt").read_text().splitlines()), 24)
            self.assertEqual(pair.read_bytes(), before)
            ids = [pair["id"] for trial in result["attempts"] for pair in trial["measurements"]["case"]["pairs"]]
            self.assertEqual(len(set(ids)), 12)

    def test_review_only_near_a_gate_or_contested_and_requires_winner_fact(self):
        class Review:
            source = "scripted_test"

            def complete(self, role, settings, prompt, payload):
                return ModelReply(json.dumps({"verdict": "reject", "fact_id": "performance/other/case"}), {})

        with tempfile.TemporaryDirectory() as path:
            journal = CallJournal(Path(path) / "reviews.sqlite3", "review")
            settings = model_settings("adaptive", reviewer_model="test")
            strong = {"candidate_id": "softmax:L5", "score": 1.5, "measurements": {"case": {
                "deltas_ms": [0.1, 0.1, 0.1], "candidate_ms": 0.2, "threshold_ms": 0.01, "speedup": 1.5, "verdict": "候选更快"}}}
            result = review_podium([strong], "goal", "adaptive", settings, journal, Review())
            self.assertEqual((result["reason"], journal.records()), ("clear_winner", []))
            nearby = {**strong, "candidate_id": "other", "score": 1.49}
            result = review_podium([strong, nearby], "goal", "adaptive", settings, journal, Review())
            self.assertEqual(result["reason"], "competing_passing_candidates")
            self.assertEqual(result["audit"]["status"], "fallback")
            self.assertIsNone(result["withheld"])


if __name__ == "__main__" and sys.argv[1:2] == ["crash"]:
    cached = source_task.cached

    def interrupt(path, identity, produce):
        value, reused = cached(path, identity, produce)
        if path.parent.name == "pairs" and not reused:
            os._exit(91)
        return value, reused

    with patch.object(source_task, "cached", side_effect=interrupt):
        fixture(Path(sys.argv[2]), "planner", {"softmax:L5": 2, "softmax:L9": 1})
