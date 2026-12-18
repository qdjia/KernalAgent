import io
import json
import sys
from contextlib import redirect_stdout
from functools import partial
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4

import torch

from intake_cases import DEV, NEGATIVE, program
from kernalagent import main, source_intake, source_task
from kernalagent.decision import CallJournal
from kernalagent.experiment import load_object, save_result, save_text
from kernalagent.model_api import ModelFailure, ModelReply
from kernalagent.pair import fingerprint
from kernalagent.source_inference import entries, infer, resolve
from kernalagent.source_runtime import inputs_for, load_entry, validate_inputs
from kernalagent.workbench_worker import run
from kernalagent.workbench import REPO, Workbench, export_source_zip


def solve(source, constraints=None):
    return infer(source, resolve(source).name, constraints or {})["args"]


class StaticIntakeTests(unittest.TestCase):
    def test_static_selection(self):
        code = "raise RuntimeError()\ndef a(x): return x.exp()\ndef b(x): return x.relu()"
        self.assertEqual(set(entries(code)), {"a", "b"})
        self.assertEqual(resolve(code, "b").name, "b")
        self.assertEqual(resolve(code + "\nb(unknown)").name, "b")
        self.assertEqual(resolve(program(DEV["helper"])).name, "compute")
        for bad in (
            code,
            code + "\ndef b(z): return z",
            "async def f(x): return x",
            "def f(x, e=get()): return x",
            "@other\ndef f(x): return x",
        ):
            with self.assertRaises(ValueError):
                resolve(bad)

    def test_aliases_renames_and_axis_propagation(self):
        original = program(DEV["pipeline"])
        changed = (
            "import torch as pt\ndef project(first, other, offset):\n"
            "    tmp = pt.matmul(first, other)\n    return pt.nn.functional.silu(tmp + offset)"
        )
        self.assertEqual(solve(original), solve(changed))
        a, b, c = [p["shape"] for p in solve(changed)]
        self.assertEqual(a[-1], b[0])
        self.assertEqual(c, b[1:])
        self.assertEqual(len(set(a + b)), 3)
        self.assertEqual(solve(program(DEV["scalar"]))[-1], {"scalar": 1e-6})
        self.assertEqual(solve("def f(x): return x.transpose(1,2).mean(-2,keepdim=True)")[0]["shape"], [5, 5, 32])
        self.assertEqual(solve("def f(x): return x.reshape(-1,128)")[0]["shape"][-1] % 128, 0)
        self.assertEqual(solve("def f(x): return x.log()")[0]["distribution"], "positive")
        self.assertEqual(solve(program(DEV["mask"]))[1]["dtype"], "bool")
        self.assertEqual(solve(program(DEV["product"]), {"a": {"dtype": "float16"}})[1]["dtype"], "float16")

    def test_contradictions_and_memory(self):
        for key in ("ambiguous", "reshape", "bug", "conflict", "dynamic", "memory"):
            with self.subTest(key=key), self.assertRaises((ValueError, MemoryError)):
                solve(*NEGATIVE[key])
        with self.assertRaises(ValueError):
            solve(program(DEV["product"]), {"a": {"rank": 3}})
        with self.assertRaises(ValueError):
            solve(program(DEV["mask"]), {"m": {"dtype": "float16"}})

    def test_generator_replay(self):
        code = "import torch\ndef f(z,i): return torch.gather(z,1,i)"
        args = solve(code, {"z": {"shape": [7, 31], "layout": "strided"}})
        case = {"args": args, "seed": 76, "name": "visible"}
        validate_inputs({"scenarios": [case]}, code, "f")
        (x, i), hashes = inputs_for(case, "cpu")
        self.assertEqual(str(i.dtype), "torch.int64")
        self.assertTrue(0 <= i.min() <= i.max() < 31)
        self.assertEqual(x.stride()[-1], 2)
        self.assertEqual(inputs_for(json.loads(json.dumps(case)), "cpu")[1], hashes)
        self.assertNotEqual(inputs_for({**case, "seed": 77}, "cpu")[1], hashes)

    def test_assistance_is_data_only_and_budgeted(self):
        class Backend:
            source = "fixture"

            def complete(self, role, settings, prompt, payload):
                self.calls += 1
                self.payload = payload
                if isinstance(self.hint, Exception):
                    raise self.hint
                return ModelReply(json.dumps({"constraints": self.hint, "reason": "test"}), {})

        backend = Backend()
        with tempfile.TemporaryDirectory() as temp:
            for i, hint in enumerate(
                (
                    {"x": {"rank": 3}},
                    {"x": {"shape": [-1]}},
                    {"x": {"dtype": "bad"}},
                    {"y": {}},
                    {"x": {"shape": [100000, 100000]}},
                    ModelFailure("timeout"),
                    ModelFailure("api_configuration_missing", attempted=False),
                )
            ):
                backend.hint, backend.calls = hint, 0
                journal = CallJournal(Path(temp) / "calls.db", str(i))
                for _ in range(2):
                    audit = source_intake.advice("def f(x): return x.relu()", "f", "goal", {}, 100000, journal, backend)
                    self.assertEqual(audit["status"], "validated" if i == 0 else "fallback")
                self.assertEqual(backend.calls, 1)
                self.assertEqual(set(backend.payload), {"source", "entry", "goal", "constraints"})


def stable_timer(fn, inputs, settings):
    return [1.0 if fn.__code__.co_filename.endswith("candidate.py") else 2.0] * settings["samples"]


def frozen_profiler():
    """Hold visible profiler evidence fixed while varying one experimental input."""
    original = source_task.profile_entry
    saved = None

    def profile(*args, **kwargs):
        nonlocal saved
        if saved is None:
            saved = original(*args, **kwargs)
        return saved

    return profile


class WorkerIntakeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.service = Workbench(tmp.name)

    def submit(self, source, mode="rules", **kwargs):
        uid = uuid4().hex
        with patch("kernalagent.workbench.subprocess.Popen"):
            job = self.service.submit_source(uid, "operator.py", source, None, None, "test", mode, **kwargs)
        folder = self.service.job_dir(uid)
        return self.service.run_dir(uid), job, folder / "source.py", folder / "inputs.json"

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
        with patch("kernalagent.workbench.subprocess.Popen"):
            self.service.resume(uid)
        run(self.service.root, uid, self.service.read_job(uid)["attempt"])
        self.assertEqual(self.service.status(uid)["status"], "finished")

        bad = {
            "scenarios": [
                {"name": "visible", "args": [{"shape": [4, 32], "dtype": "float32", "device": "cuda"}], "seed": 2}
            ]
        }
        with patch("kernalagent.workbench.subprocess.Popen"):
            job = self.service.submit_source(
                uuid4().hex, "op.py", program(DEV["repair"]), json.dumps(bad), "compute", "test", "rules"
            )
        uid = job["run_id"]
        run(self.service.root, uid, job["attempt"])
        state = self.service.status(uid)
        self.assertEqual(state["status"], "failed")
        self.assertIn("reshape", state["job"]["error"])
        with patch("kernalagent.workbench.subprocess.Popen") as launch:
            self.service.resume(uid)
            launch.assert_not_called()

    def test_graph_failure_and_checkpoint_are_terminal(self):
        for failure in ("analysis", "checkpoint"):
            root, job, *_ = self.submit(program(DEV["gate"]))
            uid = job["run_id"]
            with self.subTest(failure=failure):
                if failure == "analysis":
                    with patch("kernalagent.source_search.analyze", side_effect=TypeError("broken graph")):
                        run(self.service.root, uid, job["attempt"])
                    expected = "broken graph"
                else:
                    with (
                        patch("kernalagent.source_search.search", side_effect=SystemExit),
                        self.assertRaises(SystemExit),
                    ):
                        run(self.service.root, uid, job["attempt"])
                    self.assertEqual(self.service.status(uid)["status"], "recoverable")
                    record = root / "profile.json"
                    saved = load_object(record)
                    saved["result"][0]["graph"]["values"]["i0"]["stride"] = [0, 0]
                    save_result(record, saved)
                    before = record.read_bytes()
                    with patch("kernalagent.workbench.subprocess.Popen"):
                        self.service.resume(uid)
                    run(self.service.root, uid, self.service.read_job(uid)["attempt"])
                    self.assertEqual(record.read_bytes(), before)
                    expected = "fingerprint"
                state = self.service.status(uid)
                self.assertEqual(state["status"], "failed")
                self.assertIn(expected, state["job"]["error"])
                with patch("kernalagent.workbench.subprocess.Popen") as launch:
                    self.service.resume(uid)
                    launch.assert_not_called()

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
            with patch("kernalagent.workbench.subprocess.Popen"):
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
                patch.object(source_task, "ChatBackend", Backend),
                patch.object(source_task, "run_source", partial(source_task.run_source, measure=flat_timer)),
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
        from evaluate_feedback import workload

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
                "kernalagent.source_search.check_candidate", check
            ):
                args = self.expert(source, settings)
                source_task.run_source(*args, measure=timer)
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

    def expert(self, source, settings, **options):
        uid = uuid4().hex
        with patch("kernalagent.workbench.subprocess.Popen"):
            job = self.service.submit_source(uid, "op.py", source, json.dumps(settings), "compute", "test",
                                             search="feedback", **options)
        folder = self.service.job_dir(uid)
        return self.service.run_dir(uid), job, folder / "source.py", folder / "inputs.json"

    def test_earlier_visible_gain_changes_third_candidate(self):
        from evaluate_feedback import workload
        from kernalagent.source_feedback import combine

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
                source_task.run_source(*args, measure=timer)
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
        import evaluate_feedback as study

        root = self.service.root
        with (patch.object(study, "CASES", {"view": study.CASES["view"]}),
              patch.object(study, "POLICIES", ("feedback",)), redirect_stdout(io.StringIO())):
            schedule = {f"{r}-{n}-{p}": uuid4().hex for r, n, p in study.schedule()}
            save_result(root / "schedule.json", schedule)
            for rep in range(3):
                study.collect(root, rep)
                rows = study.replay(root)["feedback"]
                self.assertEqual(sum("run" in row for row in rows.values()), rep + 1)
                self.assertEqual(sum("error" in row for row in rows.values()), 2 - rep)
            path = root / "1-view-feedback.zip"
            original = path.read_bytes()
            path.write_bytes((root / "0-view-feedback.zip").read_bytes())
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
        from evaluate_feedback import workload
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
        with patch.object(source_task, "ChatBackend", Backend):
            with patch.object(source_task, "save_result", interrupt), self.assertRaises(SystemExit):
                source_task.run_source(*args, measure=timer)
            original = load_object(path)
            timer.reset_mock()
            for key, change in changes.items():
                with self.subTest(key=key):
                    corrupt(change)
                    with self.assertRaisesRegex(ValueError, "execution trace"):
                        source_task.run_source(*args, measure=timer)
                    timer.assert_not_called()
                    self.assertEqual(calls, [])
                    self.assertFalse(path.with_name("feedback.json").exists())
                    self.assertFalse((root / "trials/02").exists())
            save_result(path, original)
            with patch("kernalagent.source_search.execution_comparison", side_effect=AssertionError):
                source_task.run_source(*args, measure=timer)
                source_task.run_source(*args, measure=timer)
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
        from evaluate_feedback import workload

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
            with (patch.object(source_task, "profile_entry", profile), patch.object(source_task, "ChatBackend", Backend),
                  patch("kernalagent.source_search.check_candidate", check),
                  patch.object(source_intake, "check_candidate", wraps=final) as blind):
                source_task.run_source(*args, measure=timer)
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
        from evaluate_feedback import workload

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
        with (patch.object(source_task, "ChatBackend", Backend), patch.object(source_task, "save_result", interrupt),
              patch.object(source_task, "save_text", interrupt),
              patch.object(source_task, "profile_entry", wraps=source_task.profile_entry) as profile):
            for _ in range(len(stops)):
                with self.assertRaises(SystemExit):
                    source_task.run_source(*args, measure=timer)
            self.assertFalse(stops)
            source_task.run_source(*args, measure=timer)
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
                    source_task.run_source(*args, measure=timer)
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
        from evaluate_feedback import workload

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
            with self.subTest(outcome=outcome), patch.object(source_task, "ChatBackend", Backend):
                source_task.run_source(*args, measure=lambda f, x, s: [1.] * s["samples"])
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
        from evaluate_feedback import workload

        class Backend:
            source = "fixture"

            def complete(self, role, settings, prompt, payload):
                return ModelReply("{}", {})

        for name in ("gate", "dependent"):
            source, spec, _ = workload(name)
            args = self.expert(source, json.loads(spec), model_proposal=True, max_candidates=3)
            with self.subTest(name=name), patch.object(source_task, "ChatBackend", Backend):
                source_task.run_source(*args, measure=stable_timer)
                s = load_object(args[0] / "summary.json")
                self.assertEqual([f["outcome"] for f in s["feedback"]], ["passed", "proposal_rejected", "passed"])
                self.assertEqual(s["choices"][2]["decision"]["action"], "try_independent_alternative")
                self.assertTrue(s["recommended"])
                self.assertEqual(s["completed_pairs"], 36)
                export_source_zip(args[0])
        args = self.expert(source, json.loads(spec))
        source_task.run_source(*args, measure=stable_timer)
        self.assertEqual([f["strategy"] for f in load_object(args[0] / "summary.json")["feedback"]], ["reuse_expression"]*2)

    def test_graph_generated_edits(self):
        from evaluate_generation import CASES

        for name, expected in [
            ("half", ["reuse_cast"]), ("two", ["reuse_expression"] * 2),
            ("post", ["addmm"]), ("temporary", ["addmm"]), ("bf16", ["reuse_expression"]),
            ("independent", []), ("clones", []), ("roundtrip", []), ("view", []), ("different", []),
        ]:
            with self.subTest(case=name):
                source = "import torch\n\ndef " + CASES[name] + "\n"
                constraints = {"shared": {"dtype": "bfloat16"}} if name == "bf16" else None
                args = self.submit(source, constraints=constraints, generation="local", pair_budget=18)
                source_task.run_source(*args, measure=stable_timer)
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
        with patch.object(source_task, "ChatBackend", Backend), patch("kernalagent.source_search.measure_pairs") as measure:
            source_task.run_source(*args)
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
        from evaluate_generation import CASES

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
                source_task.run_source(*args, measure=timer)
            self.assertEqual((len(requests), timer.call_count), before)
            path.write_bytes(original)

        with (patch.object(source_task, "ChatBackend", Backend), patch.object(source_task, "save_result", interrupt),
              patch.object(source_task, "profile_entry", wraps=source_task.profile_entry) as profile):
            with self.assertRaises(SystemExit):
                source_task.run_source(*args, measure=timer)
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
                source_task.run_source(*args, measure=timer)
            first = root / "trials/01"
            reject(first / "choice.json", lambda r: r.update(candidate_id=r["legal"][0]))
            with self.assertRaises(SystemExit):
                source_task.run_source(*args, measure=timer)
            self.assertEqual((len(requests), timer.call_count), (1, 36))
            reject(first / "attempt.json", lambda r: r.update(score=999))
            with self.assertRaises(SystemExit):
                source_task.run_source(*args, measure=timer)
            source_task.run_source(*args, measure=timer)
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
        from evaluate_generation import CASES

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

        with patch.object(source_task, "ChatBackend", Backend):
            with patch.object(source_task, "save_result", interrupt), self.assertRaises(SystemExit):
                source_task.run_source(*args, measure=stable_timer)
            with patch("kernalagent.source_task.profile_entry", side_effect=AssertionError):
                source_task.run_source(*args, measure=stable_timer)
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
            with self.subTest(text=text), patch.object(source_task, "ChatBackend", Backend):
                replies.append(dict(start_line=3,end_line=3,replacement=text,hypothesis="test") if text else
                               {"keep_original":"No reliable savings."})
                args = self.submit("import torch\ndef f(x):\n    return (x*x).tanh()\n", max_candidates=1,
                                   model_proposal=True, constraints={"x":{"shape":[8,64]}})
                source_task.run_source(*args, measure=stable_timer)
                summary = load_object(args[0] / "summary.json")
                self.assertEqual(summary["completed_pairs"], 0)
                self.assertIn(reason, json.dumps(summary["choices"]))
                export_source_zip(args[0])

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
                patch.object(source_task, "ChatBackend", Backend),
                patch.object(source_task, "run_source", partial(source_task.run_source, measure=stable_timer)),
            ):
                with patch("kernalagent.workbench.subprocess.Popen"), redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(main(), 0)
                job = json.loads(out.getvalue())["job"]
                uid = job["run_id"]
                if flags == "--assist-inputs":
                    with patch.object(source_task, "save_result", interrupt), self.assertRaises(SystemExit):
                        run(self.service.root, uid, job["attempt"])
                    with patch("kernalagent.workbench.subprocess.Popen"):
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
                    source_task.run_source(*args, measure=timer)
            source_task.run_source(*args, measure=timer)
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
            source_task.run_source(*args, measure=timer)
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
            source_task.run_source(*args, measure=stable_timer)
        check.assert_called_once()
        summary = load_object(args[0] / "summary.json")
        self.assertFalse(summary["recommended"])
        self.assertEqual(summary["final_validation"]["status"], "failed")
        self.assertFalse((args[0] / "patch.diff").exists())
        export_source_zip(args[0])
