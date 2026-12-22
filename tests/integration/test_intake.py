import io
import json
import sys
import torch
import unittest
from kernalagent.agent import runner
from benchmarks.intake_cases import DEV, NEGATIVE, program
from contextlib import redirect_stdout
from functools import partial
from kernalagent import main
from tests.support.source import SourceFixture, solve, stable_timer
from unittest.mock import patch
from uuid import uuid4
from kernalagent.agent.model_api import ModelReply
from kernalagent.analysis.inference import infer
from kernalagent.benchmarking.experiment import load_object, save_result, save_text
from kernalagent.runtime import intake as source_intake, trials as source_task
from kernalagent.runtime.inputs import inputs_for, load_entry, validate_inputs
from kernalagent.evidence.archive import export_source_zip
from kernalagent.workbench.service import REPO
from kernalagent.workbench.worker import run


class IntakeTests(SourceFixture, unittest.TestCase):
    def test_regroup_at_each_scale(self):
        for start, divisor, expr, spec in [
            (1, 5, "z[:,1:]", {}),
            (1, 16, "z[:,1:]", {"rank": 2}),
            (2, 7, "z[:,2:]", {}),
            (1, 128, "z[:,1:]", {}),
            (1, 7, "z[1:,:].permute(1,0)", {}),
            (1, 5, "z[:,1:]", {"shape": [5, 32]}),
        ]:
            with self.subTest(expr=expr, divisor=divisor, spec=spec):
                source = f"def regroup(z): return {expr}.reshape(-1,{divisor})"
                constraints = {"z": spec}
                fn = load_entry(source, self.service.root / "regroup.py", "regroup")
                plan, estimates = source_intake.specification(source, "regroup", constraints, 1 << 20, {}, 72)
                self.assertLessEqual(max(estimates.values()), 1 << 20)
                shapes = []
                for case in [{"args": solve(source, constraints), "seed": 71}, *plan["scenarios"], plan["final"]]:
                    (z,), _ = inputs_for(case)
                    shapes.append(tuple(z.shape))
                    rows, cols = z.shape if expr.startswith("z[:,") else z.T.shape
                    self.assertEqual(fn(z).numel(), rows * (cols - start))
                if "shape" in spec:
                    self.assertEqual(set(shapes), {(5, 32)})
                else:
                    self.assertEqual(len(set(shapes)), 4)
        with self.assertRaisesRegex(ValueError, "multiple of 5"):
            solve("def f(z): return z[:,1:].reshape(-1,5)", {"z": {"shape": [4, 32]}})

    def test_cuda_type_constraints(self):
        for dtype in ("float16", "bfloat16", "float32"):
            if dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
                continue
            for args, expr, known in [
                *(("x,w,b", "torch.nn.functional.linear(x,w,b)", key) for key in ("x", "w", "b")),
                ("x,w", "x @ w.transpose(-1,-2)", "x"),
                ("x,w", "torch.matmul(x, helper(w))", "x"),
                ("x,w", "torch.mm(x,w.permute(1,0).contiguous())", "w"),
                ("x,w", "torch.bmm(x,w.transpose(-1,-2))", "x"),
                ("x,w", "x @ w[:,:].view(w.size()).reshape(w.shape)", "x"),
                ("x,w,v", "x @ w @ v", "v"),
            ]:
                with self.subTest(dtype=dtype, expr=expr, known=known):
                    source = f"import torch\ndef helper(t): return t.t()\ndef f({args}): return {expr}"
                    spec = infer(source, "f", {known: {"dtype": dtype}})["args"]
                    self.assertEqual({a["dtype"] for a in spec}, {dtype})
                    values, _ = inputs_for({"args": spec, "seed": 71})
                    fn = load_entry(source, self.service.root / "f.py", "f")
                    self.assertEqual(fn(*values).dtype, getattr(torch, dtype))
        with self.assertRaisesRegex(ValueError, "dtype conflict"):
            solve("def f(x,w): return x @ w.t()", {"x": {"dtype": "float16"}, "w": {"dtype": "float32"}})
        with self.assertRaisesRegex(ValueError, "dtype conflict"):
            solve(
                "import torch\ndef f(x,w,b): return torch.nn.functional.linear(x,w,bias=b)",
                {"b": {"dtype": "float16"}, "w": {"dtype": "float32"}},
            )
        for expr, expected in [
            ("x.float() @ w.T", ["float16", "float32"]),
            ("x.to(torch.float32) @ w", ["float16", "float32"]),
            ("x + w", ["float16", "float32"]),
            ("x.masked_fill(w,0)", ["float16", "bool"]),
            ("torch.gather(x,1,w)", ["float16", "int64"]),
        ]:
            source = f"import torch\ndef f(x,w): return {expr}"
            args = solve(source, {"x": {"dtype": "float16"}})
            self.assertEqual([a["dtype"] for a in args], expected)
            values, _ = inputs_for({"args": args, "seed": 71})
            fn = load_entry(source, self.service.root / "f.py", "f")
            self.assertEqual(fn(*values).dtype, torch.float32 if expected[1] == "float32" else torch.float16)

    def test_repair_resume_and_freeze(self):
        args = self.submit(program(DEV["repair"]))
        root = args[0]

        def interrupt(path, value):
            save_result(path, value)
            if path.name in targets:
                targets.remove(path.name)
                raise SystemExit

        def limited(fn, values):
            if values[0].shape[-1] == 33:
                raise torch.cuda.OutOfMemoryError("controlled pressure")
            return source_task.checked_call(fn, values)

        targets = {"analysis.json", "probe-1.json", "intake.json"}
        with (
            patch.object(source_task, "save_result", interrupt),
            patch.object(source_intake, "checked_call", limited),
            patch.object(source_intake, "advice", side_effect=AssertionError),
            patch.object(source_intake, "probe", wraps=source_intake.probe) as probes,
        ):
            for _ in range(3):
                with self.assertRaises(SystemExit):
                    source_intake.prepare(*args)
            source_intake.prepare(*args)
            self.assertEqual(probes.call_count, 2)
        record = load_object(root / "intake.json")["result"]
        self.assertEqual(record["adjusted_last_axes"], {"x": 16})
        self.assertEqual(record["attempts"][0]["category"], "oom")
        self.assertEqual(record["attempts"][1]["case"]["args"][0]["shape"], [5, 17])
        self.assertEqual(len(set(row["input_id"] for row in record["attempts"])), 2)
        save_text(args[-1], "{}")
        with self.assertRaisesRegex(ValueError, "changed"):
            source_intake.prepare(*args)

    def test_repair_limits(self):
        with (
            patch.object(source_intake, "checked_call", side_effect=torch.cuda.OutOfMemoryError),
            self.assertRaisesRegex(ValueError, "budget"),
        ):
            source_intake.prepare(*self.submit(program(DEV["repair"]), probes=1))
        with (
            patch.object(source_intake, "probe", side_effect=AssertionError),
            self.assertRaisesRegex(ValueError, "L3.*multiple of 8"),
        ):
            source_intake.prepare(*self.submit(program(DEV["repair"]), constraints={"x": {"shape": [5, 32]}}))
        with self.assertRaisesRegex(ValueError, "invalid implementation"):
            source_intake.prepare(*self.submit("def f(x):\n raise RuntimeError('invalid implementation')\n return x"))
        with self.assertRaisesRegex(ValueError, "independent"):
            source_intake.prepare(*self.submit(NEGATIVE["constant"][0], constraints=NEGATIVE["constant"][1]))

    def test_worker_retry_boundary(self):
        _, job, *_ = self.submit(program(DEV["repair"]))
        uid = job["run_id"]
        with patch.object(source_intake, "checked_call", side_effect=RuntimeError("device unavailable")):
            run(self.service.root, uid, job["attempt"])
        self.assertEqual(self.service.status(uid)["status"], "recoverable")
        with patch("kernalagent.workbench.service.subprocess.Popen"):
            self.service.resume(uid)
        run(self.service.root, uid, self.service.read_job(uid)["attempt"])
        self.assertEqual(self.service.status(uid)["status"], "finished")

        bad = {
            "scenarios": [
                {"name": "visible", "args": [{"shape": [4, 32], "dtype": "float32", "device": "cuda"}], "seed": 2}
            ]
        }
        with patch("kernalagent.workbench.service.subprocess.Popen"):
            job = self.service.submit_source(
                uuid4().hex, "op.py", program(DEV["repair"]), json.dumps(bad), "compute", "test", "rules"
            )
        uid = job["run_id"]
        run(self.service.root, uid, job["attempt"])
        state = self.service.status(uid)
        self.assertEqual(state["status"], "failed")
        self.assertIn("reshape", state["job"]["error"])
        with patch("kernalagent.workbench.service.subprocess.Popen") as launch:
            self.service.resume(uid)
            launch.assert_not_called()

    def test_graph_failure_and_checkpoint_are_terminal(self):
        for failure in ("analysis", "checkpoint"):
            root, job, *_ = self.submit(program(DEV["gate"]))
            uid = job["run_id"]
            with self.subTest(failure=failure):
                if failure == "analysis":
                    with patch("kernalagent.optimization.catalog.analyze", side_effect=TypeError("broken graph")):
                        run(self.service.root, uid, job["attempt"])
                    expected = "broken graph"
                else:
                    with (
                        patch("kernalagent.agent.runner.search", side_effect=SystemExit),
                        self.assertRaises(SystemExit),
                    ):
                        run(self.service.root, uid, job["attempt"])
                    self.assertEqual(self.service.status(uid)["status"], "recoverable")
                    record = root / "profile.json"
                    saved = load_object(record)
                    saved["result"][0]["graph"]["values"]["i0"]["stride"] = [0, 0]
                    save_result(record, saved)
                    before = record.read_bytes()
                    with patch("kernalagent.workbench.service.subprocess.Popen"):
                        self.service.resume(uid)
                    run(self.service.root, uid, self.service.read_job(uid)["attempt"])
                    self.assertEqual(record.read_bytes(), before)
                    expected = "fingerprint"
                state = self.service.status(uid)
                self.assertEqual(state["status"], "failed")
                self.assertIn(expected, state["job"]["error"])
                with patch("kernalagent.workbench.service.subprocess.Popen") as launch:
                    self.service.resume(uid)
                    launch.assert_not_called()

    def test_cli_model_permissions(self):
        competing = REPO / "examples/source/competing_softmax.py"
        square = self.service.root / "square.py"
        save_text(square, "import torch\ndef f(x):\n    return (x*x).tanh()\n")

        class Backend:
            source = "fixture"

            @staticmethod
            def complete(role, settings, prompt, payload):
                self.assertNotRegex(json.dumps(payload), "selection|final")
                if role == "reviewer":
                    calls.append("review")
                    reply = {"verdict": "accept", "fact_id": payload["proposed_fact_ids"][0]}
                elif "candidates" in payload:
                    calls.append("rank")
                    item = next(row for row in payload["candidates"] if row["fact_ids"])
                    reply = {"candidate_id": item["id"], "fact_id": item["fact_ids"][0]}
                elif "source_lines" in payload:
                    calls.append("patch")
                    self.assertTrue(payload["graph_regions"][0]["id"].startswith("visible/pointwise/"))
                    reply = {
                        "start_line": 3,
                        "end_line": 3,
                        "replacement": "return torch.square(x).tanh()",
                        "hypothesis": "use square",
                        "fact_ids": [payload["hotspots"][0]["id"]],
                    }
                else:
                    calls.append("assist")
                    key = "unknown" if invalid else "x" if path == square else "secondary"
                    reply = {"constraints": {key: {"shape": [9, 32]}}, "reason": "fixture"}
                return ModelReply(json.dumps(reply), {})

        def interrupt(file, value):
            save_result(file, value)
            if file.name == "analysis.json":
                raise SystemExit

        for flags, expected, invalid in [
            ("", [], False),
            ("--assist-inputs", ["assist"], False),
            ("--assist-inputs", ["assist"], True),
            ("--assist-inputs --mode rules", [], False),
            ("--mode planner", ["rank"], False),
            ("--assist-inputs --mode planner+reviewer", ["assist", "rank", "review"], False),
            ("--model-proposal", ["patch"], False),
            ("--assist-inputs --model-proposal", ["assist", "patch"], False),
        ]:
            calls = []
            path = square if "--model-proposal" in flags else competing
            argv = ["kernalagent", "optimize", "start", str(path), "--root", str(self.service.root), *flags.split()]
            if flags.endswith("rules"):
                argv.extend(["--constraints", json.dumps({k: {"shape": [4, 32]} for k in ("primary", "secondary")})])
            if path == square:
                argv.extend(["--max-candidates", "1"])
            with (
                self.subTest(flags=flags, invalid=invalid),
                patch.object(sys, "argv", argv),
                patch("kernalagent.agent.decision.ChatBackend", Backend),
                patch.object(runner, "run_source", partial(runner.run_source, measure=stable_timer)),
            ):
                with patch("kernalagent.workbench.service.subprocess.Popen"), redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(main(), 0)
                job = json.loads(out.getvalue())["job"]
                uid = job["run_id"]
                if flags == "--assist-inputs":
                    with patch.object(source_task, "save_result", interrupt), self.assertRaises(SystemExit):
                        run(self.service.root, uid, job["attempt"])
                    with patch("kernalagent.workbench.service.subprocess.Popen"):
                        self.service.resume(uid)
                run(self.service.root, uid, self.service.read_job(uid)["attempt"])
                state = self.service.status(uid)
                self.assertEqual(state["status"], "finished", state["job"]["error"])
                summary = load_object(self.service.run_dir(uid) / "summary.json")
                self.assertEqual(len(summary["attempts"]), 1 if path == square else 2)
                self.assertTrue(summary["recommended"], (summary["choices"], summary["selection"].get("skipped")))
                self.assertEqual(calls, expected)
                costs = summary["costs"]
                self.assertEqual(costs["models"]["model_calls"], len(expected))
                self.assertEqual(costs["reviewer"]["model_calls"], expected.count("review"))
                self.assertEqual(costs["planner"]["model_calls"], expected.count("rank") + expected.count("patch"))
                if "assist" in expected:
                    self.assertEqual(summary["intake"]["audit"]["status"], "fallback" if invalid else "validated")

    def test_committed_pair_and_blind_check_resume(self):
        args = self.submit(
            (REPO / "examples/source/fused_softmax.py").read_text(), constraints={"logits": {"shape": [7, 32]}}
        )
        root = args[0]
        calls = []

        def timer(fn, inputs, settings):
            calls.append(fn.__code__.co_filename)
            return stable_timer(fn, inputs, settings)

        stops = ["selection.json", "visible-aa-baseline-1.json", "final-review.json", "check-final.json"]

        def interrupt(path, row):
            save_result(path, row)
            if stops and path.name == stops[0]:
                stops.pop(0)
                raise SystemExit

        with patch.object(source_task, "save_result", interrupt), patch.object(
            source_task, "profile_entry", wraps=source_task.profile_entry
        ) as profile:
            for _ in range(len(stops)):
                with self.assertRaises(SystemExit):
                    runner.run_source(*args, measure=timer)
            runner.run_source(*args, measure=timer)
        self.assertEqual(profile.call_count, 2)
        self.assertEqual([call.kwargs["graph"] for call in profile.call_args_list], [True, False])
        self.assertEqual(len(calls), 36)
        summary = load_object(root / "summary.json")
        self.assertEqual(list(summary["selection"]["analysis"]), ["visible"])
        self.assertTrue(summary["choices"][0]["opportunities"])
        self.assertEqual(summary["completed_pairs"], 18)
        self.assertTrue(summary["recommended"])
        self.assertEqual(summary["final_validation"]["status"], "passed")
        export_source_zip(root)
        for key, other in (("final", "selection"), ("selection", "visible")):
            spec = load_object(args[-1])
            case = spec["final"] if key == "final" else spec["scenarios"][1]
            case.update(next(row for row in spec["scenarios"] if row["name"] == other), name=key)
            with self.assertRaises(ValueError):
                validate_inputs(spec, (args[2]).read_text(), "probabilities")
        spec = load_object(root / "input-spec.json")
        spec["final"]["args"] = spec["scenarios"][1]["args"]
        spec["final"]["seed"] = spec["scenarios"][1]["seed"] + 100
        save_result(root / "input-spec.json", spec)
        with self.assertRaisesRegex(ValueError, "frozen source artifact"):
            runner.run_source(*args, measure=timer)
        save_text(root / "input-spec.json", args[-1].read_bytes().decode())
        summary["final_validation"]["check"]["passed"] = False
        save_result(root / "summary.json", summary)
        with self.assertRaisesRegex(ValueError, "final validation"):
            export_source_zip(root)

    def test_failed_final_veto(self):
        args = self.submit(
            (REPO / "examples/source/fused_softmax.py").read_text(), constraints={"logits": {"shape": [5, 32]}}
        )
        with patch.object(
            source_intake, "check_candidate", return_value={"passed": False, "reason": "held-out mismatch"}
        ) as check:
            runner.run_source(*args, measure=stable_timer)
        check.assert_called_once()
        summary = load_object(args[0] / "summary.json")
        self.assertFalse(summary["recommended"])
        self.assertEqual(summary["final_validation"]["status"], "failed")
        self.assertFalse((args[0] / "patch.diff").exists())
        export_source_zip(args[0])
