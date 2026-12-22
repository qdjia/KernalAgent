from copy import deepcopy
from shutil import unpack_archive
from zipfile import ZipFile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kernalagent.benchmarking.experiment import load_object, save_result, save_text
from kernalagent.capture.attention_input import describe
from kernalagent.studies.model_transfer import (LOGIT_TOLERANCE, guarded_model, input_identity, logit_check, make_guarded,
                                        run_transfer, transfer_manifest, verify_diagnosis, verify_errors, verify_transfer,
                                        verify_workload)
from kernalagent.benchmarking.pair import fingerprint
from kernalagent.runtime.trials import FASTER
from kernalagent.agent.search import score
from kernalagent.runtime.trials import check_candidate

try:
    import torch
except ImportError:
    torch = None


ARCHIVE = Path(__file__).resolve().parents[2] / "portfolio/model-transfer/evidence.zip"


class ModelTransferTests(unittest.TestCase):
    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA required")
    def test_cuda_prepared_sample_starts_from_a_fresh_state(self):
        from kernalagent.benchmarking.timing import measure

        token = torch.zeros(1, device="cuda")
        states = []

        def prepare():
            state = token.clone()
            states.append(state)
            return (state,)

        samples = measure(lambda state: state.add_(1), (token,), warmup=2, samples=3, block_size=1, prepare=prepare)
        self.assertEqual(len(samples), 3)
        self.assertEqual([state.item() for state in states], [1] * 5)
        self.assertEqual(token.item(), 0)

    @unittest.skipIf(torch is None, "PyTorch required")
    def test_guard_checks_shape_dtype_and_stride(self):
        from types import SimpleNamespace

        x = torch.zeros((1, 2, 2), dtype=torch.float16)
        norm = SimpleNamespace(forward=lambda value: value + 1, weight=None, variance_epsilon=1e-5)
        counts = {"candidate": 0, "fallback": 0}
        dispatch = make_guarded(norm, lambda value, weight, eps: value + 2, [describe(x)], counts)
        for tensor in (x, x.float(), x.transpose(-1, -2), x[:, :1]):
            dispatch(tensor)
        self.assertEqual(counts, {"candidate": 1, "fallback": 3})

    @unittest.skipIf(torch is None, "PyTorch required")
    def test_bad_rmsnorm_fails_at_numerical_or_alias_check(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        hidden = torch.tensor([[[2048, 768, -112], [12, -256, 64]]], dtype=torch.float16, device=device)
        weight = torch.ones(3, dtype=torch.float16, device=device)

        def official(x, w, eps):
            value = x.float()
            return w * (value * torch.rsqrt(value.square().mean(-1, keepdim=True) + eps)).to(x.dtype)

        def correct(x, w, eps):
            return w * torch.nn.functional.rms_norm(x.float(), (x.shape[-1],), eps=eps).to(x.dtype)

        def wrong_axis(x, w, eps):
            value = x.float()
            return w * (value * torch.rsqrt(value.square().mean(-2, keepdim=True) + eps)).to(x.dtype)

        def low_precision(x, w, eps):
            return w * (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps))

        settings = {"rtol": 0.001, "atol": 0.0001}
        arguments = (hidden, weight, 1e-5)
        self.assertTrue(check_candidate(official, correct, arguments, settings)["passed"])
        for candidate, reason in ((wrong_axis, "Tensor-likes"), (low_precision, "Tensor-likes"),
                                  (lambda x, w, eps: x, "input alias")):
            with self.subTest(candidate=candidate.__name__):
                result = check_candidate(official, candidate, arguments, settings)
                self.assertFalse(result["passed"])
                self.assertIn(reason, result["reason"])
                self.assertEqual(score({"held_out": result}, {"held_out": {"verdict": FASTER, "speedup": 2.0}}),
                                 (None, "correctness_failed"))

    def test_failed_model_diagnostics_prevent_performance_workers(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            plan = {"run_ids": ["trial"]}
            save_result(root / "plan.json", plan)
            save_result(root / "diagnosis.json", {"plan_sha256": fingerprint(plan), "validation": {
                "primary": {"passed": False}}})
            with patch("kernalagent.studies.model_transfer.subprocess.run") as worker:
                with self.assertRaisesRegex(ValueError, "diagnostics failed"):
                    run_transfer(root, root)
            self.assertFalse((root / "runs").exists())
            worker.assert_not_called()

    def test_independent_inputs_even_with_new_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            unpack_archive(ARCHIVE, root)
            plan = load_object(root / "plan.json")
            diagnosis = load_object(root / "diagnosis.json")
            original = load_object(root / "postcheck.json")
            primary = {**diagnosis["validation"]["primary"], **plan["primary"]}
            held = diagnosis["validation"]["held_out"]
            for replace_held, replace_post in ((True, None), (False, primary), (False, held), (True, primary)):
                with self.subTest(held=replace_held, post=bool(replace_post)):
                    doc = deepcopy(diagnosis)
                    if replace_held:
                        doc["validation"]["held_out"] = {**primary, "prompt": held["prompt"]}
                    post = {**original, **(replace_post or {}), "prompt": original["prompt"]}
                    save_result(root / "diagnosis.json", doc)
                    save_result(root / "postcheck.json", post)
                    save_text(root / "SHA256SUMS", "\n".join(transfer_manifest(root, plan)) + "\n")
                    with self.assertRaisesRegex(ValueError, "duplicate effective input"):
                        verify_transfer(root)
            for key in ("mask", "ids"):
                doc = deepcopy(diagnosis)
                doc["validation"]["held_out"].update(ids=primary["ids"][:], mask=primary["mask"][:])
                doc["validation"]["held_out"][key][0] += 1
                with self.assertRaisesRegex(ValueError, "padding"):
                    verify_diagnosis(plan, doc)

    def test_frozen_input_detects_changed_tokens_prompt_and_role_before_resume(self):
        import json
        from ctypes import c_float
        with ZipFile(ARCHIVE) as archive:
            plan = json.loads(archive.read("plan.json"))
            diagnosis = json.loads(archive.read("diagnosis.json"))
        plan.update(validation_version=3, validation_steps=1, input_commitments={})
        cases = diagnosis["validation"]
        single = cases["single_token"] = deepcopy(cases["primary"])
        single.update(ids=plan["primary"]["ids"][-1:], mask=[1])
        single["guards"]["prefill"] = single["guards"]["decode"]
        for role, report in cases.items():
            inputs = plan["primary"] if role == "primary" else report
            report.update(consumed_tokens=[report["consumed_decode_token"]], cache_lengths=[0, len(inputs["ids"])])
            report["input_sha256"] = plan["input_commitments"][role] = input_identity(
                plan, role, inputs["ids"], inputs["mask"], report["consumed_tokens"])
            for row in report["fixed_logits"].values():
                row.update(max_excess=c_float(-LOGIT_TOLERANCE["atol"]).value, nonfinite_count=0, tolerance=LOGIT_TOLERANCE,
                           extrema=[[0, 0., 0.], [0, 0., 0.]])
        diagnosis["plan_sha256"] = fingerprint(plan)
        verify_diagnosis(plan, diagnosis)
        held = cases["held_out"]
        for key, value in (("ids", [*held["ids"][:-1], held["ids"][-1] + 1]), ("prompt", "different"),
                           ("input_sha256", input_identity(plan, "primary", held["ids"], held["mask"], held["consumed_tokens"]))):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "identity|prompt"):
                verify_workload(plan, {**held, key: value}, "held_out", greedy=True)
        with tempfile.TemporaryDirectory() as temp, patch("kernalagent.studies.model_transfer.subprocess.run") as worker:
            root = Path(temp)
            # A restored diagnostic must be checked before any new worker starts.
            held["ids"][-1] += 1
            save_result(root / "plan.json", plan)
            save_result(root / "diagnosis.json", diagnosis)
            with self.assertRaisesRegex(ValueError, "identity"):
                run_transfer(root, root)
            worker.assert_not_called()

    def test_transfer_consistency_even_with_new_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            unpack_archive(ARCHIVE, root)
            plan = load_object(root / "plan.json")
            diagnosis = load_object(root / "diagnosis.json")
            self.assertEqual(verify_transfer(root)["pairs"], 108)
            for path, value in (
                ("fixed_logits.decode.passed", False), ("greedy.candidate_tokens", [1, 2]),
                ("fixed_logits.decode.candidate_dtype", "torch.float32"), ("fixed_logits.prefill.candidate_shape", [1]),
                ("fixed_logits.decode.max_abs_error", float("nan")), ("fixed_logits.decode.candidate_token", 1),
                ("consumed_decode_token", -1), ("fixed_calls.candidate", 0), ("dispatch_by_phase.decode.candidate", 0),
            ):
                with self.subTest(path=path):
                    changed = deepcopy(diagnosis)
                    row = changed["validation"]["out_of_domain" if path.startswith("dispatch") else "primary"]
                    *keys, field = path.split(".")
                    for key in keys:
                        row = row[key]
                    row[field] = value
                    with self.assertRaises(ValueError):
                        verify_diagnosis(plan, changed)
            for path in ("postcheck.json", "runs/01/summary.json", "diagnosis.json"):
                saved = (root / path).read_bytes()
                doc = load_object(root / path)
                report = doc["model_correctness"] if "runs" in path else doc["validation"]["held_out"] if "diagnosis" in path else doc
                report["fixed_logits"]["decode"]["passed"] = False
                save_result(root / path, doc)
                save_text(root / "SHA256SUMS", "\n".join(transfer_manifest(root, plan)) + "\n")
                with self.assertRaisesRegex(ValueError, "numerical"):
                    verify_transfer(root)
                (root / path).write_bytes(saved)

    @unittest.skipIf(torch is None, "PyTorch required")
    def test_logit_relative_margin(self):
        x = torch.tensor([100.])
        tolerance = {"atol": .01, "rtol": .01}
        row = logit_check(x, x + .5, tolerance)
        self.assertGreater(row["max_abs_error"], tolerance["atol"])
        self.assertTrue(row["passed"])
        self.assertFalse(logit_check(x, x + 2, tolerance)["passed"])
        self.assertFalse(logit_check(x, x * float("inf"), tolerance)["passed"])

        left = torch.tensor([1000., 0.], dtype=torch.float16)
        right = torch.tensor([1000.5, .015625], dtype=torch.float16)
        for atol in (.015625, .02):
            tol = {"atol": atol, "rtol": .001}
            row = logit_check(left, right, tol)
            verify_errors(row, tol, 3, "decode")
            self.assertEqual([point[0] for point in row["extrema"]], [0, 1])
        verify_errors(row, LOGIT_TOLERANCE, 2, "decode")
        changed = deepcopy(row["extrema"])
        changed[0][2] = 1001.
        for key, value in (("extrema", changed), ("max_abs_error", .6), ("max_excess", -.002),
                           ("max_excess", .1), ("nonfinite_count", 1), ("tolerance", {"rtol": -1, "atol": 0})):
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify_errors({**row, key: value}, LOGIT_TOLERANCE, 3, "decode")

    def test_historical_fp16_bounds_without_witnesses(self):
        row = {"passed": True, "nonfinite_count": 0, "tolerance": LOGIT_TOLERANCE, "max_excess": -.02,
               "max_abs_error": .5}
        for key, value in (("max_abs_error", 1e8), ("max_abs_error", -1), ("max_abs_error", float("inf")),
                           ("max_abs_error", True), ("max_abs_error", 66), ("max_excess", -66),
                           ("max_excess", float("nan")), ("max_excess", .1), ("nonfinite_count", 1)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify_errors({**row, key: value}, LOGIT_TOLERANCE, 2, "decode")
        with self.assertRaises(ValueError):
            verify_errors({**row, "max_abs_error": 1e8}, LOGIT_TOLERANCE, 1, "decode")
        with self.assertRaises(ValueError):
            verify_errors({**row, "max_abs_error": 0, "max_excess": -.001}, LOGIT_TOLERANCE, 2, "decode")

    @unittest.skipIf(torch is None, "PyTorch required")
    def test_cached_decode_and_single_prefill_share_layout(self):
        from types import SimpleNamespace
        x = torch.ones(1, 1, 576, dtype=torch.float16)
        norm = SimpleNamespace(forward=lambda hidden: hidden, weight=None, variance_epsilon=None)
        model = torch.nn.Module()
        model.forward = lambda value, **kwargs: norm.forward(value)
        plan = {"domains": [describe(x)], "target_phases": ["decode"]}
        calls, seen = {"candidate": 0, "fallback": 0}, []
        with guarded_model(model, norm, lambda hidden, *_: hidden + 1, plan, calls, seen):
            self.assertIs(model(x), x)
            for n in range(5):
                cache = SimpleNamespace(get_seq_length=lambda: n)
                self.assertEqual(model(x, past_key_values=cache).mean().item(), 2 if n else 1)
            for bad in (x.float(), x.expand(1, 2, 576), torch.ones(1, 1, 1152, dtype=x.dtype)[..., ::2]):
                self.assertIs(model(bad, past_key_values=cache), bad)
        self.assertEqual(calls, {"candidate": 4, "fallback": 5})
        self.assertEqual(seen[:6], [0, 0, 1, 2, 3, 4])
