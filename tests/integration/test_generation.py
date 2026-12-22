import json
import unittest
from kernalagent.agent import runner
from tests.support.source import SourceFixture, stable_timer
from unittest.mock import Mock, patch
from kernalagent.agent.model_api import ModelReply
from kernalagent.benchmarking.experiment import load_object, save_result
from kernalagent.benchmarking.pair import fingerprint
from kernalagent.runtime import trials as source_task
from kernalagent.evidence.archive import export_source_zip


class GenerationTests(SourceFixture, unittest.TestCase):
    def test_graph_generated_edits(self):
        from benchmarks.evaluate_generation import CASES

        for name, expected in [
            ("half", ["reuse_cast"]), ("two", ["reuse_expression"] * 2),
            ("post", ["addmm"]), ("temporary", ["addmm"]), ("bf16", ["reuse_expression"]),
            ("independent", []), ("clones", []), ("roundtrip", []), ("view", []), ("different", []),
        ]:
            with self.subTest(case=name):
                source = "import torch\n\ndef " + CASES[name] + "\n"
                constraints = {"shared": {"dtype": "bfloat16"}} if name == "bf16" else None
                args = self.submit(source, constraints=constraints, generation="local", pair_budget=18)
                runner.run_source(*args, measure=stable_timer)
                summary = load_object(args[0] / "summary.json")
                self.assertEqual([item["strategy"] for item in summary["selection"]["eligible"]], expected)
                self.assertEqual(summary["costs"]["models"]["model_calls"], 0)
                self.assertEqual(summary["recommended"], bool(expected))
                self.assertEqual(summary["completed_pairs"], 18 if expected else 0)
                if len(expected) == 2:
                    self.assertEqual(summary["stop"], "pair_budget")
                if name == "bf16":
                    self.assertIn("shared_ = shared * shared", (args[0] / "candidate.py").read_text())

    def test_wrong_integer_proposal_never_reaches_measurement(self):
        class Backend:
            source = "fixture"

            def complete(self, role, settings, prompt, payload):
                refs = [r["id"] for r in payload["hotspots"] if r["line"] == 4]
                return ModelReply(json.dumps(dict(start_line=4, end_line=4, replacement="return indices + 1000001",
                                                  hypothesis="combine additions", fact_ids=refs)), {})

        args = self.submit("import torch\ndef f(x):\n    indices = x.long()\n"
                           "    return indices + 999994 + 1 + 1 + 1 + 1 + 1 + 1\n",
                           max_candidates=1, model_proposal=True)
        root = args[0]
        with patch("kernalagent.agent.decision.ChatBackend", Backend), patch("kernalagent.agent.runner.measure_pairs") as measure:
            runner.run_source(*args)
            measure.assert_not_called()
        summary = load_object(root / "summary.json")
        trial, = summary["attempts"]
        self.assertEqual(summary["choices"][0]["audit"]["status"], "validated")
        self.assertEqual(trial["outcome"], "correctness_failed")
        self.assertIn("torch.int64 output must match exactly", trial["correctness"]["visible"]["reason"])
        self.assertIn("torch.int64 output must match exactly", (root / "report.md").read_text(encoding="utf8"))
        self.assertNotIn("max_abs_error", trial["correctness"]["visible"])
        self.assertEqual((summary["completed_pairs"], summary["remaining_budget"]), (0, 18))
        self.assertIsNone(summary["selected"])
        self.assertFalse(summary["recommended"])
        self.assertEqual(summary["final_validation"]["status"], "skipped_no_winner")
        self.assertTrue((root / trial["folder"] / "candidate.py").is_file())
        for name in ("candidate.py", "patch.diff", "check-final.json"):
            self.assertFalse((root / name).exists())
        export_source_zip(root)

    def test_planner_reordering_and_resealed_checkpoints(self):
        from benchmarks.evaluate_generation import CASES

        timer = Mock(wraps=stable_timer)
        requests = []

        class Backend:
            source = "fixture"

            def complete(self, role, settings, prompt, payload):
                requests.append(payload)
                if "candidates" in payload:
                    last = payload["candidates"][-1]
                    reply = dict(candidate_id=last["id"], fact_id=last["fact_ids"][0])
                else:
                    reply = dict(keep_original="No further edit", fact_ids=payload["graph_regions"][0]["evidence"])
                return ModelReply(json.dumps(reply), {})

        args = self.submit("import torch\n\ndef " + CASES["two"] + "\n", "planner", max_candidates=2,
                           model_proposal=True, constraints={"x": {"shape": [32, 128]}})
        root = args[0]
        stops = ["selection.json", "choice.json", "attempt.json", "choice.json"]

        def interrupt(path, record):
            save_result(path, record)
            if stops and path.name == stops[0]:
                stops.pop(0)
                raise SystemExit

        def reseal(path, edit):
            record = load_object(path)
            edit(record["result"])
            save_result(path, dict(record, sha256=fingerprint(record["result"])))

        def reject(path, edit):
            original = path.read_bytes()
            reseal(path, edit)
            before = len(requests), timer.call_count
            with self.assertRaises(ValueError):
                runner.run_source(*args, measure=timer)
            self.assertEqual((len(requests), timer.call_count), before)
            path.write_bytes(original)

        with (patch("kernalagent.agent.decision.ChatBackend", Backend), patch.object(source_task, "save_result", interrupt),
              patch.object(source_task, "profile_entry", wraps=source_task.profile_entry) as profile):
            with self.assertRaises(SystemExit):
                runner.run_source(*args, measure=timer)
            selection = root / "selection.json"
            for edit in (
                lambda r: r["eligible"][0].update(hypothesis="tampered"),
                lambda r: r["eligible"][0].update(edits=[]),
                lambda r: r["eligible"].pop(),
                lambda r: r["eligible"].reverse(),
                lambda r: r["eligible"][0].update(evidence=[]),
                lambda r: r["eligible"][0].update(opportunities=[]),
                lambda r: r.update(generation="local-v1"),
                lambda r: r.update(mixed=False),
                lambda r: r.update(targets={}),
            ):
                reject(selection, edit)
            self.assertFalse((root / "trials").exists())
            self.assertEqual(requests, [])
            reseal(selection, lambda r: r.update(analysis_ms=123.5))
            with self.assertRaises(SystemExit):
                runner.run_source(*args, measure=timer)
            first = root / "trials/01"
            reject(first / "choice.json", lambda r: r.update(candidate_id=r["legal"][0]))
            with self.assertRaises(SystemExit):
                runner.run_source(*args, measure=timer)
            self.assertEqual((len(requests), timer.call_count), (1, 36))
            reject(first / "attempt.json", lambda r: r.update(score=999))
            with self.assertRaises(SystemExit):
                runner.run_source(*args, measure=timer)
            runner.run_source(*args, measure=timer)
            self.assertEqual((profile.call_count, len(requests), timer.call_count), (2, 2, 36))
        summary = load_object(root / "summary.json")
        self.assertEqual(summary["selection"]["analysis_ms"], 123.5)
        legal = [item["id"] for item in requests[0]["candidates"]]
        self.assertEqual(len(legal), 2)
        self.assertEqual([a["candidate_id"] for a in summary["attempts"]], [legal[-1], "proposal-1"])
        self.assertEqual(summary["attempts"][1]["outcome"], "keep_original")
        self.assertEqual((summary["completed_pairs"], summary["reused_pairs"], summary["remaining_budget"]), (18, 18, 18))
        self.assertEqual(summary["costs"]["models"]["model_calls"], 2)
        self.assertNotRegex(json.dumps(requests), "selection|final")
        export_source_zip(root)

    def test_mixed_generation_budget_and_recovery(self):
        from benchmarks.evaluate_generation import CASES

        source = "import torch\n\ndef " + CASES["mixed"] + "\n"
        args = self.submit(source, max_candidates=3, model_proposal=True, constraints={"x": {"shape": [32, 128]}})
        root = args[0]
        requests = []

        class Backend:
            source = "fixture"

            def complete(self, role, settings, prompt, payload):
                requests.append(payload)
                region, = payload["graph_regions"]
                return ModelReply(json.dumps({
                    "start_line": 4, "end_line": 7,
                    "replacement": "return torch.softmax(x, dim=-1), torch.sigmoid(x) + torch.sigmoid(x)",
                    "hypothesis": "use native normalization", "fact_ids": region["evidence"],
                }), {"total_tokens": 37})

        def interrupt(path, content):
            save_result(path, content)
            if path.name == "choice.json" and content["result"]["candidate_id"] == "proposal-1":
                raise SystemExit

        with patch("kernalagent.agent.decision.ChatBackend", Backend):
            with patch.object(source_task, "save_result", interrupt), self.assertRaises(SystemExit):
                runner.run_source(*args, measure=stable_timer)
            with patch("kernalagent.runtime.trials.profile_entry", side_effect=AssertionError):
                runner.run_source(*args, measure=stable_timer)
        summary = load_object(root / "summary.json")
        payload, = requests
        self.assertNotRegex(json.dumps(payload), "selection|final")
        self.assertEqual(len(payload["attempted"]), 1)
        self.assertTrue(payload["graph_regions"][0]["values"])
        self.assertEqual({i["origin"] for i in summary["selection"]["eligible"]},
                         {"existing_rule", "model_generation", "local_generation"})
        self.assertEqual([t["outcome"] for t in summary["attempts"]], ["passed"] * 3)
        self.assertEqual((summary["completed_pairs"],summary["reused_pairs"],summary["remaining_budget"]), (54,18,0))
        self.assertEqual(summary["costs"]["models"]["model_calls"], 1)
        export_source_zip(root)

    def test_proposal_duplicates_precision_and_keep(self):
        replies = []
        class Backend:
            source = "scripted"

            def complete(self, role, settings, prompt, payload):
                return ModelReply(json.dumps(dict(replies.pop(), fact_ids=[payload["hotspots"][0]["id"]])), {})

        for text, reason in [("return ( x * x ).tanh()", "duplicate AST"),
                             ("return x.to(torch.float16).float()", "unsupported tensor attribute"),
                             ("return x.float().tanh()", "preserve explicit casts"),
                             ("return torch.square(x, out=x)", "output writes"),
                             ("fixed = 42\nreturn fixed", "depend on a local tensor"),
                             (None, "keep_original")]:
            with self.subTest(text=text), patch("kernalagent.agent.decision.ChatBackend", Backend):
                replies.append(dict(start_line=3,end_line=3,replacement=text,hypothesis="test") if text else
                               {"keep_original":"No reliable savings."})
                args = self.submit("import torch\ndef f(x):\n    return (x*x).tanh()\n", max_candidates=1,
                                   model_proposal=True, constraints={"x":{"shape":[8,64]}})
                runner.run_source(*args, measure=stable_timer)
                summary = load_object(args[0] / "summary.json")
                self.assertEqual(summary["completed_pairs"], 0)
                self.assertIn(reason, json.dumps(summary["choices"]))
                export_source_zip(args[0])
