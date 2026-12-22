import json
import tempfile
import unittest
from tests.support.source import solve
from benchmarks.intake_cases import DEV, NEGATIVE, program
from pathlib import Path
from kernelagent.agent.decision import CallJournal
from kernelagent.agent.model_api import ModelFailure, ModelReply
from kernelagent.analysis.inference import entries, resolve
from kernelagent.runtime import intake as source_intake
from kernelagent.runtime.inputs import inputs_for, validate_inputs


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
