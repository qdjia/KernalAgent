import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kernalagent.experiment import save_result
from kernalagent.attention_input import describe
from kernalagent.model_transfer import make_guarded, run_transfer
from kernalagent.pair import fingerprint
from kernalagent.source_search import FASTER, score
from kernalagent.source_task import check_candidate

try:
    import torch
except ImportError:
    torch = None


class ModelTransferTests(unittest.TestCase):
    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA required")
    def test_cuda_prepared_sample_starts_from_a_fresh_state(self):
        from kernalagent.benchmark import measure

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
            with patch("kernalagent.model_transfer.subprocess.run") as worker:
                with self.assertRaisesRegex(ValueError, "diagnostics failed"):
                    run_transfer(root, root)
            self.assertFalse((root / "runs").exists())
            worker.assert_not_called()
