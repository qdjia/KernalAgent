import io
import json
import subprocess
import sys
import unittest
from kernelagent.agent import runner
from contextlib import redirect_stdout
from functools import partial
from pathlib import Path
from tests.support.source import SourceFixture, frozen_profiler, stable_timer
from unittest.mock import Mock, patch
from uuid import uuid4
from kernelagent.agent.model_api import ModelReply
from kernelagent.benchmarking.experiment import load_object, save_result, save_text
from kernelagent.benchmarking.pair import fingerprint
from kernelagent.runtime import intake as source_intake, trials as source_task
from kernelagent.evidence.archive import export_source_zip
from kernelagent.workbench.worker import run


class FeedbackTests(SourceFixture, unittest.TestCase):
    def test_expert_graph_feedback_excludes_private_inputs(self):
        requests = []

        class Backend:
            source = "scripted"

            def complete(self, role, settings, prompt, payload):
                requests.append((settings, payload))
                return ModelReply(
                    json.dumps(
                        {
                            "start_line": 3,
                            "end_line": 3,
                            "replacement": "return torch.square(x).tanh()",
                            "hypothesis": "square",
                            "fact_ids": [payload["hotspots"][0]["id"]],
                        }
                    ),
                    {},
                )

        def scene(name, n, dtype):
            return dict(name=name, seed=42, args=[dict(shape=[n, 32], dtype=dtype, device="cuda")])

        def flat_timer(fn, inputs, settings):
            return [1.0] * settings["samples"]

        for n in (733, 937):
            uid = uuid4().hex
            spec = {"scenarios": [scene("shown", 16, "float32"), scene("private", n, "float16")]}
            with patch("kernelagent.workbench.service.subprocess.Popen"):
                job = self.service.submit_source(
                    uid,
                    "op.py",
                    "import torch\ndef f(x):\n    return (x*x).tanh()",
                    json.dumps(spec),
                    "f",
                    "measure",
                    holdouts=["private"],
                    model_proposal=True,
                    execution_feedback=True,
                )
            with (
                patch("kernelagent.agent.decision.ChatBackend", Backend),
                patch.object(runner, "run_source", partial(runner.run_source, measure=flat_timer)),
            ):
                run(self.service.root, uid, job["attempt"])
            state = self.service.status(uid)
            self.assertEqual(state["status"], "finished", state["job"]["error"])
            self.assertEqual(len(requests), 2)
            for settings, payload in requests:
                self.assertNotIn("holdouts", settings)
                self.assertNotRegex(json.dumps(payload), r"private|float16|\[(733|937), 32\]")
                self.assertEqual(list(payload["input_layouts"]), ["shown"])
                self.assertTrue(payload["graph_regions"][0]["id"].startswith("shown/"))
            revision = requests[1][1]
            self.assertEqual(list(revision["previous_attempts"][0]["performance"]), ["shown"])
            self.assertIn("visible_execution", revision)
            export_source_zip(self.service.run_dir(uid))
            requests.clear()

    def test_visible_feedback_counterfactuals_and_screening(self):
        from benchmarks.evaluate_feedback import workload

        source, spec, _ = workload("gate")
        settings = json.loads(spec)
        settings.update(samples=5, rounds=2)
        profile = frozen_profiler()
        expected = {
            "numeric": ("avoid_failed_contract", "reuse_expression"),
            "regression": ("switch_after_regression", "reuse_expression"),
            "within_noise": ("amplify_below_noise", "combine_reuse"),
            "passed": ("extend_visible_gain", "combine_reuse"),
            "unstable": (None, None),
        }

        original_check = source_task.check_candidate
        for case, (action, strategy) in expected.items():
            def timer(fn, inputs, config):
                path = Path(fn.__code__.co_filename)
                if path.name == "original.py":
                    return [2.] * 5
                if path.parent.name == "02":
                    return [3.] * 5
                if case == "unstable":
                    return [1., 1., 1., 5., 5.]
                return [dict(regression=3., within_noise=2.).get(case, 1.)] * 5

            def check(base, candidate, inputs, config):
                if case == "numeric" and Path(candidate.__code__.co_filename).parent.name == "01":
                    return dict(passed=False, kind="numeric", reason="injected mismatch")
                return original_check(base, candidate, inputs, config)

            with self.subTest(case=case), patch.object(source_task, "profile_entry", profile), patch(
                "kernelagent.agent.runner.check_candidate", check
            ):
                args = self.expert(source, settings)
                runner.run_source(*args, measure=timer)
                summary = load_object(args[0] / "summary.json")
                if case == "unstable":
                    self.assertEqual(summary["stop"], "measurement_unstable")
                    self.assertEqual(len(summary["attempts"]), 1)
                    continue
                self.assertEqual(summary["choices"][1]["decision"]["action"], action)
                self.assertEqual(summary["feedback"][1]["strategy"], strategy)
                self.assertEqual(summary["recommended"], case == "passed")
                if case == "passed":
                    self.assertEqual(summary["selected"], summary["attempts"][0]["candidate_id"])
                    self.assertEqual(summary["completed_pairs"], 18)
                if case == "numeric":
                    self.assertEqual(summary["completed_pairs"], 6)
                export_source_zip(args[0])

    def test_earlier_visible_gain_changes_third_candidate(self):
        from benchmarks.evaluate_feedback import workload
        from kernelagent.agent.feedback import combine

        source, spec, _ = workload("gate")
        source = source.replace("return a + b", "c = x.abs() + x.abs()\n    return a + b + c")
        profile = frozen_profiler()
        runs = []
        for first in (1., 2.):
            def timer(fn, inputs, settings):
                path = Path(fn.__code__.co_filename)
                value = 2. if path.name == "original.py" else first if path.parent.name == "01" else 3.
                return [value] * settings["samples"]

            args = self.expert(source, json.loads(spec), max_candidates=3, pair_budget=54)
            with patch.object(source_task, "profile_entry", profile):
                runner.run_source(*args, measure=timer)
            export_source_zip(args[0])
            result = load_object(args[0] / "summary.json")
            runs.append(result["feedback"])
            self.assertEqual(result["recommended"], first == 1.)
        gain, noise = runs
        self.assertEqual(gain[1], noise[1])
        self.assertEqual(gain[1]["outcome"], "regression")
        self.assertNotEqual(gain[2]["candidate_id"], noise[2]["candidate_id"])
        self.assertEqual(gain[2]["strategy"], "combine_reuse")
        self.assertEqual(noise[2]["strategy"], "reuse_expression")
        left, right, _ = result["selection"]["eligible"]
        self.assertIsNone(combine(source, right, left, {gain[1]["ast_sha256"]}))

    def test_feedback_experiment_identity(self):
        from benchmarks import evaluate_feedback as study

        root = self.service.root
        with (patch.object(Path, "hardlink_to", side_effect=PermissionError(13, "denied")),
              patch.object(study, "CASES", {"view": study.CASES["view"]}),
              patch.object(study, "POLICIES", ("feedback",)), redirect_stdout(io.StringIO())):
            schedule = {f"{r}-{n}-{p}": uuid4().hex for r, n, p in study.schedule()}
            save_result(root / "schedule.json", schedule)
            for rep in range(3):
                study.collect(root, rep)
                rows = study.replay(root)["feedback"]
                self.assertEqual(sum("run" in row for row in rows.values()), rep + 1)
                self.assertEqual(sum("error" in row for row in rows.values()), 2 - rep)
            path = root / "1-view-feedback.zip"
            with patch.object(study, "run", side_effect=AssertionError("repeated measurement")):
                before = path.with_suffix(".json").read_bytes()
                path.unlink()
                with patch.object(Path, "hardlink_to", side_effect=OSError(5, "I/O error")), self.assertRaises(OSError):
                    study.collect(root, 1)
                self.assertFalse(path.exists())
                study.collect(root, 1)
                study.collect(root, 1)
                self.assertEqual(before, path.with_suffix(".json").read_bytes())
            original = path.read_bytes()
            path.write_bytes((root / "0-view-feedback.zip").read_bytes())
            with self.assertRaisesRegex(ValueError, "target differs"):
                study.collect(root, 1)
            self.assertEqual(path.read_bytes(), (root / "0-view-feedback.zip").read_bytes())
            with self.assertRaisesRegex(ValueError, "run_id"):
                study.replay(root)
            path.write_bytes(original)
            cost = path.with_suffix(".json")
            side = load_object(cost)
            for change in (dict(run_id="wrong"), dict(wall_ms=-1), dict(peak_bytes=-1), dict(index=2)):
                save_result(cost, dict(side, **change))
                with self.assertRaisesRegex(ValueError, "side cost"):
                    study.replay(root)
            cost.write_text(json.dumps(dict(side, wall_ms=float("inf"))))
            with self.assertRaisesRegex(ValueError, "side cost"):
                study.replay(root)
            save_result(cost, side)
            source, inputs, budget = study.workload("view")
            for definition in ((source + "# changed", inputs, budget), (source, inputs, budget + 1),
                               (source, json.dumps(dict(json.loads(inputs), samples=7)), budget),
                               (source, inputs.replace("1024", "512"), budget)):
                with patch.object(study, "workload", return_value=definition), self.assertRaisesRegex(ValueError, "workload"):
                    study.replay(root)
            with patch.object(study, "POLICIES", ("staged",)):
                save_result(root / "schedule.json", {k.replace("feedback", "staged"): v for k, v in schedule.items()})
                for ext in ("json", "zip"):
                    (root / f"0-view-staged.{ext}").write_bytes((root / f"0-view-feedback.{ext}").read_bytes())
                with self.assertRaisesRegex(ValueError, "workload"):
                    study.replay(root)

    def test_trace_must_be_verified_before_feedback_or_replay(self):
        from benchmarks.evaluate_feedback import workload
        from copy import deepcopy

        source, spec, budget = workload("gate")
        args = self.expert(source, json.loads(spec), model_proposal=True, execution_feedback=True, pair_budget=budget)
        root = args[0]
        path = root / "trials/01/trace.json"
        calls = []
        timer = Mock(side_effect=lambda fn, values, settings: [1.] * settings["samples"])

        class Backend:
            source = "fixture"

            def complete(self, role, settings, prompt, payload):
                calls.append(payload)
                refs = payload["graph_regions"][0]["evidence"]
                return ModelReply(json.dumps(dict(keep_original="insufficient evidence", fact_ids=refs)), {})

        def interrupt(file, value):
            save_result(file, value)
            if file == path:
                raise SystemExit

        def corrupt(change):
            record = deepcopy(original)
            scene = record["result"]["scenarios"]["visible"]
            change(scene, scene["candidate"])
            save_result(path, dict(record, sha256=fingerprint(record["result"])))

        changes = {
            "dispatch_count": lambda s, t: t.update(dispatch_count=99999),
            "repeats": lambda s, t: t.update(repeats=1),
            "missing": lambda s, t: t["sequence"].pop(),
            "extra": lambda s, t: t["sequence"].append(t["sequence"][0]),
            "expression": lambda s, t: t["sequence"][0].update(expression="x.nonexistent()"),
            "location": lambda s, t: t["sequence"][0].update(line=999),
            "swapped": lambda s, t: s.update(baseline=t, candidate=s["baseline"]),
            "input": lambda s, t: s.update(input_sha256=[]),
            "kernel_count": lambda s, t: t.update(kernel_count=999),
            "kernel_time": lambda s, t: t.update(kernel_cuda_us=0.123),
            "names": lambda s, t: t.update(kernel_names=["other"]),
            "copies": lambda s, t: t.update(device_copy_or_set_events=999),
        }
        with patch("kernelagent.agent.decision.ChatBackend", Backend):
            with patch.object(source_task, "save_result", interrupt), self.assertRaises(SystemExit):
                runner.run_source(*args, measure=timer)
            original = load_object(path)
            timer.reset_mock()
            for key, change in changes.items():
                with self.subTest(key=key):
                    corrupt(change)
                    with self.assertRaisesRegex(ValueError, "execution trace"):
                        runner.run_source(*args, measure=timer)
                    timer.assert_not_called()
                    self.assertEqual(calls, [])
                    self.assertFalse(path.with_name("feedback.json").exists())
                    self.assertFalse((root / "trials/02").exists())
            save_result(path, original)
            with patch("kernelagent.agent.runner.execution_comparison", side_effect=AssertionError):
                runner.run_source(*args, measure=timer)
                runner.run_source(*args, measure=timer)
            timer.assert_not_called()
            self.assertEqual(len(calls), 1)
            facts = calls[0]["visible_feedback"][0]["execution"]["facts"]
            self.assertEqual(facts["execution/visible/candidate/totals"]["dispatch_count"], 21)
        export_source_zip(root)
        for key in ("expression", "dispatch_count"):
            corrupt(changes[key])
            with self.assertRaisesRegex(ValueError, "execution trace"):
                export_source_zip(root)  # Rebuilds SHA256SUMS before verification.

    def test_private_outcomes_do_not_reopen_generation(self):
        from benchmarks.evaluate_feedback import workload

        source, spec, _ = workload("gate")
        requests, runs = [], []
        profile = frozen_profiler()
        original_check = source_task.check_candidate

        class Backend:
            source = "fixture"

            def complete(self, role, settings, prompt, payload):
                requests.append(payload)
                refs = payload["graph_regions"][0]["evidence"]
                return ModelReply(json.dumps(dict(keep_original="insufficient evidence", fact_ids=refs)), {})

        for change in ("none", "selection", "selection_check", "final"):
            spec_copy = json.loads(spec)
            if change.startswith("selection"):
                spec_copy["scenarios"][1].update(seed=732)
                spec_copy["scenarios"][1]["args"][0]["shape"][0] = 733
            if change == "final":
                spec_copy["final"].update(seed=874)

            def timer(fn, inputs, settings):
                if inputs[0].shape[0] == 733:
                    return [1.] * settings["samples"]
                return stable_timer(fn, inputs, settings)

            def final(*args):
                if change == "final":
                    return dict(passed=False, kind="numeric", reason="private final failure")
                return original_check(*args)

            def check(base, candidate, inputs, config):
                if change == "selection_check" and inputs[0].shape[0] == 733:
                    return dict(passed=False, kind="numeric", reason="private failure")
                return original_check(base, candidate, inputs, config)

            args = self.expert(source, spec_copy, model_proposal=True)
            with (patch.object(source_task, "profile_entry", profile), patch("kernelagent.agent.decision.ChatBackend", Backend),
                  patch("kernelagent.agent.runner.check_candidate", check),
                  patch.object(source_intake, "check_candidate", wraps=final) as blind):
                runner.run_source(*args, measure=timer)
                self.assertEqual(blind.call_count, int(change in ("none", "final")))
            row = load_object(args[0] / "summary.json")
            self.assertEqual(row["recommended"], change == "none")
            self.assertEqual(row["released"], 9 if change == "selection_check" else 0)
            self.assertEqual(row["costs"]["models"]["model_calls"], 1)
            self.assertEqual(row["feedback"][1]["outcome"], "keep_original")
            runs.append((row["freeze"]["stop"], row["feedback"], [c["decision"] for c in row["choices"]]))
            export_source_zip(args[0])
            wrong = "unrelated-candidate maximized the minimum measured scenario speedup"
            save_result(args[0] / "summary.json", dict(row, reason=wrong))
            with self.assertRaisesRegex(ValueError, "decision reason"):
                export_source_zip(args[0])
            save_result(args[0] / "summary.json", row)
            save_text(args[0] / "report.md", wrong)
            with self.assertRaisesRegex(ValueError, "report differs"):
                export_source_zip(args[0])
        self.assertEqual(runs[1:], runs[:1] * 3)
        self.assertEqual(requests[1:], requests[:1] * 3)
        self.assertEqual(requests[0]["visible_feedback"][0]["origin"], "local_generation")
        self.assertNotIn("private final failure", json.dumps(requests))

    def test_feedback_repair_and_checkpoint_integrity(self):
        from benchmarks.evaluate_feedback import workload

        calls = []
        source = "import torch\ndef compute(x):\n    return (x*x).tanh()\n"
        args = self.expert(source, json.loads(workload("gate")[1]), model_proposal=True)
        root = args[0]

        class Backend:
            source = "fixture"

            def complete(self, role, settings, prompt, payload):
                calls.append(payload)
                edit = "return x.tanh()" if len(calls) == 1 else "return torch.square(x).tanh()"
                return ModelReply(json.dumps(dict(start_line=3, end_line=3, replacement=edit, hypothesis="square",
                                                  fact_ids=[payload["hotspots"][0]["id"]])), {})

        stops = ["selection.json", "journal", "choice.json", "candidate.py", "check-visible.json", "feedback.json", "choice.json",
                 "visible-aa-baseline-1.json", "freeze.json", "selection-aa-baseline-1.json", "screen.json", "check-final.json"]

        def interrupt(path, record):
            if path.name == "choice.json" and stops and stops[0] == "journal":
                self.assertEqual(len(calls), 1)
                stops.pop(0)
                raise SystemExit
            (save_text if isinstance(record, str) else save_result)(path, record)
            if stops and path.name == stops[0]:
                stops.pop(0)
                raise SystemExit

        timer = Mock(wraps=stable_timer)
        with (patch("kernelagent.agent.decision.ChatBackend", Backend), patch.object(source_task, "save_result", interrupt),
              patch.object(source_task, "save_text", interrupt),
              patch.object(source_task, "profile_entry", wraps=source_task.profile_entry) as profile):
            for _ in range(len(stops)):
                with self.assertRaises(SystemExit):
                    runner.run_source(*args, measure=timer)
            self.assertFalse(stops)
            runner.run_source(*args, measure=timer)
            for file, edit in (
                ("trials/01/feedback.json", lambda r: r["fact"].update(outcome="passed")),
                ("trials/02/choice.json", lambda r: r["decision"].update(parent="proposal-2")),
                ("trials/02/choice.json", lambda r: r["decision"].update(available=100)),
                ("freeze.json", lambda r: r.update(shortlist=[])),
            ):
                path = root / file
                original = path.read_bytes()
                record = load_object(path)
                edit(record["result"])
                save_result(path, dict(record, sha256=fingerprint(record["result"])))
                with self.assertRaises(ValueError):
                    runner.run_source(*args, measure=timer)
                with self.assertRaises(ValueError):
                    export_source_zip(root)
                path.write_bytes(original)
            self.assertEqual(profile.call_count, 1)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1]["visible_feedback"][0]["check"]["kind"], "numeric")
        self.assertEqual(timer.call_count, 36)
        s = load_object(root / "summary.json")
        self.assertEqual((s["selected"], s["completed_pairs"], s["reused_pairs"]), ("proposal-2", 18, 18))
        export_source_zip(root)

    def test_model_feedback_noop_alias_and_duplicate(self):
        # A long-lived Windows Kineto session can drop all activity for the single-op
        # workload. Use a fresh worker, as in production, without synthesizing facts.
        subprocess.run([sys.executable, "-m", "unittest",
                        "tests.integration.test_feedback.FeedbackTests.check_model_feedback"], check=True)

    def check_model_feedback(self):
        from benchmarks.evaluate_feedback import workload

        calls = []

        class Backend:
            source = "fixture"

            def complete(self, role, settings, prompt, payload):
                calls.append(payload)
                edit = edits[len(calls)-1]
                return ModelReply(json.dumps(dict(start_line=3, end_line=3, replacement=edit, hypothesis="test",
                                                  fact_ids=[payload["hotspots"][0]["id"]])), {})

        for body, edits, outcome in [
            ("x*x", ("return torch.mul(x, x)", "return torch.square(x)"), "within_noise"),
            ("x + 0, x + 0", ("v = x + 0\nreturn v, v", "return torch.add(x, 0), x + 0"), "correctness_failed"),
            ("(x*x).tanh()", ("return x.tanh()", "return ( x.tanh() )"), "proposal_rejected"),
        ]:
            calls.clear()
            source = f"import torch\ndef compute(x):\n    return {body}\n"
            args = self.expert(source, json.loads(workload("gate")[1]), generation="rules",
                               model_proposal=True, execution_feedback=True)
            with self.subTest(outcome=outcome), patch("kernelagent.agent.decision.ChatBackend", Backend):
                runner.run_source(*args, measure=lambda f, x, s: [1.] * s["samples"])
                summary = load_object(args[0] / "summary.json")
                self.assertEqual(len(calls), 2)
                first = calls[1]["visible_feedback"][0]
                if outcome == "within_noise":
                    self.assertTrue(first["execution"]["same_signature"])
                    self.assertEqual(summary["completed_pairs"], 18)
                elif outcome == "correctness_failed":
                    self.assertEqual(first["check"]["kind"], "alias")
                    self.assertEqual(summary["completed_pairs"], 9)
                else:
                    self.assertEqual(summary["feedback"][1]["outcome"], outcome)
                    self.assertIn("duplicate AST", summary["feedback"][1]["rejection"])
                    self.assertEqual(summary["completed_pairs"], 0)
                self.assertIsNone(summary["selected"])
                export_source_zip(args[0])

    def test_feedback_after_model_rejection_and_conflict(self):
        from benchmarks.evaluate_feedback import workload

        class Backend:
            source = "fixture"

            def complete(self, role, settings, prompt, payload):
                return ModelReply("{}", {})

        for name in ("gate", "dependent"):
            source, spec, _ = workload(name)
            args = self.expert(source, json.loads(spec), model_proposal=True, max_candidates=3)
            with self.subTest(name=name), patch("kernelagent.agent.decision.ChatBackend", Backend):
                runner.run_source(*args, measure=stable_timer)
                s = load_object(args[0] / "summary.json")
                self.assertEqual([f["outcome"] for f in s["feedback"]], ["passed", "proposal_rejected", "passed"])
                self.assertEqual(s["choices"][2]["decision"]["action"], "try_independent_alternative")
                self.assertTrue(s["recommended"])
                self.assertEqual(s["completed_pairs"], 36)
                export_source_zip(args[0])
        args = self.expert(source, json.loads(spec))
        runner.run_source(*args, measure=stable_timer)
        self.assertEqual([f["strategy"] for f in load_object(args[0] / "summary.json")["feedback"]], ["reuse_expression"]*2)
