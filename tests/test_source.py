import ast
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from kernalagent.attention_input import pack_tensor
from kernalagent.source_replay import captured_digests, restore_capture
from kernalagent.source_rules import find_rewrites, rewrite_source
from kernalagent.source_runtime import check_reference, checked_call, guard, load_entry, materialize_cases, measure_entry, validate_inputs
from kernalagent.source_search import run_source_search
from kernalagent.source_task import check_candidate, measure_pairs, review_results
from kernalagent.workbench import Workbench

try:
    import torch
except ImportError:
    torch = None

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "source"


class SourceTests(unittest.TestCase):
    def test_local_rewrites_preserve_masked_attention(self):
        for stem, entry, expected in (("fused_softmax", "probabilities", "torch.softmax(logits, dim=-1)"),
                                      ("unmasked_attention", "unmasked_attention", "dropout_p=0.0, is_causal=False"),
                                      ("masked_attention", "masked_attention", None)):
            source = (EXAMPLES / f"{stem}.py").read_text(encoding="utf-8")
            rules = find_rewrites(source, entry)
            if expected:
                self.assertEqual(len(rules), 1)
                result = rewrite_source(source, entry, rules[0])
                self.assertIn(expected, result)
                if entry == "unmasked_attention":
                    self.assertIn("scale=0.125).contiguous()", result)
                ast.parse(result)
            else:
                self.assertEqual(rules, [])

    def test_argument_and_sdpa_backend_constraints(self):
        raw = json.loads((EXAMPLES / "unmasked_attention.json").read_text(encoding="utf-8"))
        source = (EXAMPLES / "unmasked_attention.py").read_text(encoding="utf-8")
        raw["scenarios"][0]["args"][0]["device"] = "cpu"
        with self.assertRaisesRegex(ValueError, "use CUDA"):
            validate_inputs(raw, source, "unmasked_attention")
        raw["scenarios"][0]["args"][0].update(device="cuda", shape=[1, 1, 512, 64])
        rule = find_rewrites(source, "unmasked_attention")[0]
        self.assertIn("without GQA", guard(rule, ["query", "key", "value"], raw["scenarios"]))

    def test_reviewer_cannot_accept_failed_correctness(self):
        class Journal:
            def call(self, turn, role, settings, backend, prompt, payload, validate):
                self.payload = payload
                validate({"verdict": "accept", "evidence": ["correctness/example"]})

        journal = Journal()
        with self.assertRaisesRegex(ValueError, "conflicts with correctness"):
            review_results({"mode": "adaptive"}, journal, {"example": {"passed": False}}, {}, {"id": "sdpa:L5"})
        self.assertEqual(journal.payload["candidate"]["id"], "sdpa:L5")

    def test_subprocess_exit_preserves_pair_and_does_not_measure_it_again(self):
        with tempfile.TemporaryDirectory() as home:
            child = Path(__file__).with_name("source_crash_worker.py")
            worker = subprocess.run([sys.executable, str(child), "fixture", home], capture_output=True, timeout=20)
            self.assertEqual(worker.returncode, 91, worker.stderr)
            root = Path(home)
            committed = list((root / "pairs").glob("*.json"))
            self.assertEqual(len(committed), 1)
            before = committed[0].read_bytes()
            calls = []

            def measure(value, *_):
                calls.append(value)
                return [float(value)]

            result = measure_pairs(root, "case", {"baseline": 2, "candidate": 1}, (), {"rounds": 2},
                                   "fixture", lambda *_: None, measure=measure)
            self.assertEqual(result["reused_pairs"], 1)
            self.assertEqual(len(result["pairs"]), 6)
            self.assertEqual(len(calls), 10)
            self.assertEqual(committed[0].read_bytes(), before)


@unittest.skipIf(torch is None, "PyTorch required to construct captures")
class SourceReplayTests(unittest.TestCase):
    SOURCE = "import torch\n\ndef forward(x, weight, eps):\n    return x * weight + eps\n"

    def example(self):
        hidden = torch.arange(6, dtype=torch.float32).reshape(2, 3).T
        weight = torch.tensor([1.0, 2.0])
        return {"format": "operator_replay_v1", "args": [{"tensor": pack_tensor(hidden)}, {"tensor": pack_tensor(weight)},
                                                        {"scalar": 0.001}], "output": pack_tensor(hidden * weight + 0.001),
                "workload": {"model": "fixture", "revision": "test", "stage": "decode", "layer": 6,
                             "upstream_symbol": "fixture.forward", "upstream_url": "https://example.com/model.py",
                             "prompt_source": "fixture", "source_sha256": hashlib.sha256(self.SOURCE.encode()).hexdigest()}}

    def test_captured_scalar_and_strided_tensor_share_safe_correctness_path(self):
        capture = self.example()
        raw = {"scenarios": [{"name": "decode", "capture": capture}]}
        case = validate_inputs(raw, self.SOURCE, "forward")["scenarios"][0]
        inputs, expected = restore_capture(capture, "cpu")
        self.assertEqual(inputs[0].stride(), (1, 3))
        self.assertEqual(inputs[1].shape, (2,))
        self.assertEqual(inputs[2], 0.001)
        self.assertNotIn("data", case["args"][0])
        with torch.no_grad():
            fn = load_entry(self.SOURCE, Path("fixture.py"), "forward")
            check = check_reference(checked_call(fn, inputs), expected, {"rtol": 0, "atol": 0})
            self.assertEqual(check["max_abs_error"], 0)
            with self.assertRaisesRegex(ValueError, "mutated an input"):
                checked_call(lambda x, w, eps: x.add_(eps), inputs)

        capture["args"][0]["tensor"] = pack_tensor(inputs[0].contiguous())
        changed = validate_inputs(raw, self.SOURCE, "forward")["scenarios"][0]
        self.assertNotEqual(captured_digests(case)[0], captured_digests(changed)[0])
        with self.assertRaisesRegex(ValueError, "source fingerprint"):
            validate_inputs(raw, self.SOURCE + "\n", "forward")
        capture["args"][0]["tensor"]["data"] = "invalid@"
        with self.assertRaisesRegex(ValueError, "replay tensor payload"):
            validate_inputs(raw, self.SOURCE, "forward")

    def test_source_worker_rejects_changed_sealed_capture_before_cuda(self):
        with tempfile.TemporaryDirectory(prefix="ka-src-") as temp:
            workbench = Workbench(temp)
            run_id = "a" * 32
            capture = self.example()
            raw = {"scenarios": [{"name": "decode", "capture": capture}]}
            with patch("kernalagent.workbench.subprocess.Popen"):
                job = workbench.submit_source(run_id, "fixture.py", self.SOURCE, json.dumps(raw), "forward", "test", "rules")
            folder = workbench.job_dir(run_id)
            capture["args"][2]["scalar"] = 0.002
            (folder / "inputs.json").write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "input specification fingerprint changed"):
                run_source_search(workbench.run_dir(run_id), job, folder / "source.py", folder / "inputs.json", measure=None)

    def test_two_tensor_replay_checks_second_output_and_layout(self):
        source = self.SOURCE.replace("return x * weight + eps", "return x * weight + eps, x + eps")
        capture = self.example()
        (x, _, epsilon), _ = restore_capture(capture, "cpu")
        capture["output"] = {"tuple": [capture["output"], pack_tensor(x + epsilon)]}
        capture["workload"].update(outputs=["output", "weights"], source_sha256=hashlib.sha256(source.encode()).hexdigest())
        raw = {"scenarios": [{"name": "decode", "capture": capture}]}
        settings = validate_inputs(raw, source, "forward")
        inputs, expected = restore_capture(capture, "cpu")
        fn = load_entry(source, Path("fixture.py"), "forward")
        result = check_reference(checked_call(fn, inputs), expected, settings)
        self.assertEqual(result["output_max_abs_errors"], [0.0, 0.0])
        self.assertEqual(expected[1].stride(), x.stride())
        for alternative in ("x + eps + 1", "(x + eps).contiguous()"):
            other = load_entry(source.replace(", x + eps", ", " + alternative), Path("candidate.py"), "forward")
            self.assertFalse(check_candidate(fn, other, inputs, settings)["passed"])

    def test_grouped_eager_decode_preserves_explicit_mask_and_both_outputs(self):
        path = EXAMPLES.parents[1] / "portfolio/source-eager-attention/evidence.zip"
        with ZipFile(path) as bundle:
            source = bundle.read("original.py").decode("utf-8")
            spec = json.loads(bundle.read("input-spec.json"))
        entry = "llama_eager_attention"
        [rule] = find_rewrites(source, entry)
        settings = validate_inputs(spec, source, entry)
        self.assertIsNone(guard(rule, list(rule.arguments), settings["scenarios"]))
        decode = settings["scenarios"][1]
        wrong_groups = {**decode, "args": [*decode["args"][:6], {"scalar": 2}, decode["args"][7]]}
        self.assertIn("GQA groups", guard(rule, list(rule.arguments), [wrong_groups]))

        generator = torch.Generator().manual_seed(1)
        q = torch.randn((1, 4, 1, 8), generator=generator, dtype=torch.float16)
        k, v = (torch.randn((1, 2, 5, 8), generator=generator, dtype=torch.float16) for _ in range(2))
        mask = torch.zeros((1, 1, 1, 5), dtype=torch.float16)
        mask[..., :2] = torch.finfo(torch.float16).min
        args = (q, k, v, mask, 8**-0.5, 0.0, 2, False)
        baseline = load_entry(source, Path("baseline.py"), entry)
        candidate = load_entry(rewrite_source(source, entry, rule), Path("candidate.py"), entry)
        self.assertTrue(check_candidate(baseline, candidate, args, settings)["passed"])
        _, weights = candidate(*args)
        self.assertEqual(weights.shape, (1, 4, 1, 5))
        self.assertEqual(torch.count_nonzero(weights[..., :2]).item(), 0)

    def test_gqa_rejects_effectful_first_repeat_statement(self):
        with ZipFile(EXAMPLES.parents[1] / "portfolio/source-eager-attention/evidence.zip") as bundle:
            source = bundle.read("original.py").decode("utf-8")
        helper = next(stmt for stmt in ast.parse(source).body if isinstance(stmt, ast.FunctionDef) and stmt.name == "repeat_kv")
        doc = helper.body[0]
        self.assertIsNotNone(ast.get_docstring(helper))
        self.assertTrue(find_rewrites(source, "llama_eager_attention"))
        lines = source.splitlines(keepends=True)
        lines[doc.lineno - 1:doc.end_lineno] = ["    hidden_states = hidden_states + 1\n"]
        self.assertFalse(find_rewrites("".join(lines), "llama_eager_attention"))

    def test_scalar_first_capture_reaches_cuda_events(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required for event timing")
        source = self.SOURCE.replace("forward(x, weight, eps)", "forward(eps, x, weight)")
        capture = self.example()
        x, weight, eps = capture["args"]
        capture["args"] = [eps, x, weight]
        capture["workload"]["source_sha256"] = hashlib.sha256(source.encode()).hexdigest()
        raw = {"warmup": 1, "samples": 5, "block_size": 2, "scenarios": [{"name": "decode", "capture": capture}]}
        settings = validate_inputs(raw, source, "forward")
        [(_, inputs, _)], references = materialize_cases(settings, raw)
        fn = load_entry(source, Path("fixture.py"), "forward")
        with torch.no_grad():
            self.assertEqual(check_reference(checked_call(fn, inputs), references["decode"], settings)["max_abs_error"], 0)
            timings = measure_entry(fn, inputs, settings)
        self.assertEqual(len(timings), 5)
        self.assertTrue(all(sample > 0 for sample in timings))


class RMSNormRuleTests(unittest.TestCase):
    def test_rms_norm_keeps_float_accumulation_and_cast_before_weight(self):
        from kernalagent.source_capture import ENTRY, rms_norm_adapter

        class Upstream:
            def forward(self, hidden_states):
                input_dtype = hidden_states.dtype
                hidden_states = hidden_states.to(torch.float32)
                variance = hidden_states.pow(2).mean(-1, keepdim=True)
                hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
                return self.weight * hidden_states.to(input_dtype)

        source, _, _ = rms_norm_adapter(Upstream.forward)
        [rule] = find_rewrites(source, ENTRY)
        self.assertEqual(rule.rule, "rms_norm")
        code = rewrite_source(source, ENTRY, rule)
        self.assertIn("hidden_states.to(torch.float32)", code)
        self.assertIn("eps=variance_epsilon", code)
        self.assertIn("return weight * hidden_states.to(input_dtype)", code)
        self.assertFalse(find_rewrites(source.replace("mean(-1", "mean(0"), ENTRY))
        cases = [{"name": "decode", "args": [{"shape": [1, 1, 4], "dtype": "float16"}, {"shape": [4], "dtype": "float16"},
                                             {"scalar": 1e-5}]}]
        self.assertIsNone(guard(rule, list(rule.arguments), cases))
        cases[0]["args"][1]["shape"] = [1, 4]
        self.assertIn("matching 1-D weight", guard(rule, list(rule.arguments), cases))
