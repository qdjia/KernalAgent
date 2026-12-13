import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from intake_cases import DEV, NEGATIVE, program
from kernalagent import source_intake, source_task
from kernalagent.decision import CallJournal
from kernalagent.experiment import load_object, save_result, save_text
from kernalagent.model_api import ModelFailure, ModelReply
from kernalagent.source_inference import entries, infer, resolve
from kernalagent.source_runtime import inputs_for, validate_inputs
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


class WorkerIntakeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.service = Workbench(tmp.name)

    def submit(self, source, **kwargs):
        uid = uuid4().hex
        with patch("kernalagent.workbench.subprocess.Popen"):
            job = self.service.submit_source(uid, "operator.py", source, None, None, "test", "rules", **kwargs)
        folder = self.service.job_dir(uid)
        return self.service.run_dir(uid), job, folder / "source.py", folder / "inputs.json"

    def test_repair_resume_and_freeze(self):
        args = self.submit(program(DEV["repair"]))
        root = args[0]

        def interrupt(path, value):
            save_result(path, value)
            if path.name in targets:
                targets.remove(path.name)
                raise SystemExit

        targets = {"analysis.json", "probe-1.json", "intake.json"}
        with (
            patch.object(source_task, "save_result", interrupt),
            patch.object(source_intake, "advice", side_effect=AssertionError),
            patch.object(source_intake, "probe", wraps=source_intake.probe) as probes,
        ):
            for _ in range(3):
                with self.assertRaises(SystemExit):
                    source_intake.prepare(*args)
            source_intake.prepare(*args)
            self.assertEqual(probes.call_count, 2)
        record = load_object(root / "intake.json")["result"]
        self.assertEqual(record["adjusted_last_axes"], {"x": 33})
        self.assertEqual(record["attempts"][0]["category"], "reshape")
        self.assertEqual(len(set(row["input_id"] for row in record["attempts"])), 2)
        save_text(args[-1], "{}")
        with self.assertRaisesRegex(ValueError, "changed"):
            source_intake.prepare(*args)

    def test_repair_limits(self):
        for kw, reason in (({"probes": 1}, "budget"), ({"constraints": {"x": {"shape": [5, 32]}}}, "no free")):
            with self.assertRaisesRegex(ValueError, reason):
                source_intake.prepare(*self.submit(program(DEV["repair"]), **kw))
        with self.assertRaisesRegex(ValueError, "invalid implementation"):
            source_intake.prepare(*self.submit("def f(x):\n raise RuntimeError('invalid implementation')\n return x"))
        with self.assertRaisesRegex(ValueError, "independent"):
            source_intake.prepare(*self.submit(NEGATIVE["constant"][0], constraints=NEGATIVE["constant"][1]))

    def test_committed_pair_and_blind_check_resume(self):
        args = self.submit(
            (REPO / "examples/source/fused_softmax.py").read_text(), constraints={"logits": {"shape": [7, 32]}}
        )
        root = args[0]
        calls = []

        def timer(fn, inputs, settings):
            calls.append(fn.__code__.co_filename)
            return stable_timer(fn, inputs, settings)

        stops = ["visible-aa-baseline-1.json", "final-review.json", "check-final.json"]

        def interrupt(path, row):
            save_result(path, row)
            if stops and path.name == stops[0]:
                stops.pop(0)
                raise SystemExit

        with patch.object(source_task, "save_result", interrupt):
            for _ in range(3):
                with self.assertRaises(SystemExit):
                    source_task.run_source(*args, measure=timer)
            source_task.run_source(*args, measure=timer)
        self.assertEqual(len(calls), 36)
        summary = load_object(root / "summary.json")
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
