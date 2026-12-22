import hashlib
import tempfile
import unittest
from pathlib import Path

from kernelagent.capture.attention import select_backend
from kernelagent.capture.attention_input import deployment_choice
from kernelagent.agent.decision import DecisionContext, payload_for, validate_choice
from kernelagent.benchmarking.experiment import TIMING_METHOD, load_case, save_result
from kernelagent.agent.facts import fact_table
from kernelagent.benchmarking.pair import PairSpec, measure_pair
from kernelagent.benchmarking.rounds import validate_attention_probe

try:
    import torch
except ImportError:
    torch = None


class AttentionProbeTests(unittest.TestCase):
    def test_unavailable_backend_cannot_enter_the_plan(self):
        probe = {"input_sha256": "fingerprint", "backends": {
            "torch_builtin": {"supported": True, "actual_backend": "sdpa_math"},
            "sdpa_math": {"supported": True, "actual_backend": "sdpa_math"},
            "sdpa_efficient": {"supported": False, "reason": "kernel rejected mask"},
            "sdpa_flash": {"supported": False, "reason": "not compiled"},
            "sdpa_cudnn": {"supported": False, "reason": "runtime unavailable"},
        }}
        self.assertEqual(select_backend(probe), "sdpa_math")
        with self.assertRaisesRegex(ValueError, "not compiled"):
            select_backend(probe, "sdpa_flash")
        with self.assertRaisesRegex(ValueError, "kernel rejected mask"):
            validate_attention_probe("decode", probe, "fingerprint", ["torch_builtin", "sdpa_efficient"])
        with self.assertRaisesRegex(ValueError, "current input"):
            validate_attention_probe("decode", probe, "changed", ["torch_builtin", "sdpa_math"])

    def test_finish_with_measured_evidence_cannot_request_another_pair(self):
        evidence = {f"prefill/{phase}/{n}/complete.json": {"scenario": "prefill", "phase": phase,
                    "comparison": "torch_builtin", "correctness_passed": True}
                    for phase, ns in (("aa", (1,)), ("ab", (1, 2))) for n in ns}
        assessments = {"prefill": {"torch_builtin": {"verdict": "候选更慢", "candidate": "sdpa_math",
                       "rounds": 2, "median_speedup": 0.5, "median_delta_ms": -0.04, "threshold_ms": 0.002}}}
        finish = {"action_id": "finish", "kind": "finish", "parameters": {"stop_reason": "evidence_sufficient"},
                  "rationale": "settled prefill", "evidence": list(evidence)}
        context = DecisionContext("prefill only", 1, assessments, (finish,), evidence, {"prefill": {}})
        facts = fact_table(assessments, evidence, 1)
        payload, actions, references = payload_for(context, facts)
        choice = {"action_id": "a1", **payload["legal_actions"][0]["claims"][0]}
        result = validate_choice(context, facts, actions, references, {**choice, "verdict": "finish_with_evidence"}, finish)
        self.assertEqual(result["selected"]["reason_code"], "evidence_sufficient")
        with self.assertRaisesRegex(ValueError, "conflicts"):
            validate_choice(context, facts, actions, references, {**choice, "verdict": "request_more_evidence"}, finish)

    def test_identical_dispatch_does_not_recommend_replacement(self):
        supported = {"torch_builtin": "sdpa_efficient", "sdpa_efficient": "sdpa_efficient"}
        choice = deployment_choice("torch_builtin", "sdpa_efficient", supported, "候选更快")
        self.assertEqual(choice["recommended_request"], "torch_builtin")
        self.assertEqual(choice["deployment_reason"], "same_dispatch")


@unittest.skipIf(torch is None, "PyTorch CPU is required for tensor replay tests")
class AttentionReplayTests(unittest.TestCase):
    @staticmethod
    def example():
        from kernelagent.capture.attention_input import pack_tensor

        q = torch.zeros(1, 1, 4, 2).transpose(1, 2)
        k = torch.zeros(1, 3, 2, 2).transpose(1, 2)
        v = torch.tensor([[[[123., 123.], [2., 2.], [6., 6.]],
                           [[456., 456.], [5., 5.], [9., 9.]]]])
        mask = torch.tensor([[[[False, True, True]]]])
        expected = torch.tensor([[[[4., 4.]], [[4., 4.]], [[7., 7.]], [[7., 7.]]]])
        return {"format": "sdpa_replay_v1", "workload": {"model": "test decoder", "stage": "decode"},
                "sdpa": {"enable_gqa": True, "is_causal": False, "scale": 1.0},
                "tensors": {name: pack_tensor(tensor) for name, tensor in
                            (("q", q), ("k", k), ("v", v), ("mask", mask), ("output", expected))}}

    def test_single_token_decode_reads_all_valid_keys_after_padding(self):
        from kernelagent.capture.attention_input import restore_inputs, unpack_tensor, validate_input

        sample = self.example()
        validate_input(sample, [1, 4, 1, 2], "float32")
        q, k, v, mask = restore_inputs(sample, "cpu")
        self.assertEqual(list(k.stride()), sample["tensors"]["k"]["stride"])
        expected = unpack_tensor(sample["tensors"]["output"], "cpu")
        actual = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask, **sample["sdpa"])
        torch.testing.assert_close(actual, expected)
        incorrect = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True, scale=1.0)
        self.assertEqual(incorrect[0, 0, 0, 0].item(), 123.)
        with self.assertRaisesRegex(ValueError, "cached single-token decode"):
            validate_input({**sample, "sdpa": {**sample["sdpa"], "is_causal": True}}, [1, 4, 1, 2], "float32")

    def test_changed_capture_is_rejected_and_committed_pair_is_reused(self):
        sample = self.example()
        fields = {"shape": [1, 4, 1, 2], "dtype": "float32", "warmup": 0, "samples": 1, "seed": 0}
        with tempfile.TemporaryDirectory(prefix="ka-") as directory:
            root = Path(directory)
            config, data = root / "c.json", root / "qkv.json"
            save_result(data, sample)
            save_result(config, {**fields, "operator": "attention", "input_file": data.name})
            _, original = load_case(config)
            spec = PairSpec("a" * 32, "decode", "ab", "torch_builtin", 3, config,
                            hashlib.sha256(config.read_bytes()).hexdigest(), original["sha256"],
                            ("torch_builtin", "sdpa_math"), 1)
            calls = []

            def bench(_, name, destination, *, block_size, pair_execution):
                calls.append(name)
                save_result(destination, {"schema_version": 1, "implementation": name, "pair_execution": pair_execution,
                    "correctness": {"passed": True, "capture_check": {"passed": True}}, "latencies_ms": [0.001],
                    "implementation_details": {"requested_backend": name, "actual_backend": "sdpa_math",
                                               "aten_dispatch_ops": ["aten::_scaled_dot_product_attention_math"]},
                    "conditions": {"operator": "attention", "axis": None, "config": fields,
                        "input_generation": "captured_sdpa_v1", "input_sha256": spec.input_sha256,
                        "accumulation_dtype": "backend_dependent", "timing_method": TIMING_METHOD,
                        "device": {"name": "test", "compute_capability": [0, 0], "total_memory_bytes": 0, "driver_version": "test"},
                        "runtime": {"pytorch": "test", "cuda": "test", "python": "test", "os": "test"},
                        "verification": {"reference": "sdpa_math", "rtol": 0, "atol": 0}}})

            output = root / "r"
            complete = measure_pair(spec, output, benchmark=bench)
            reused = measure_pair(spec, output, benchmark=bench)
            self.assertEqual(calls, ["torch_builtin", "sdpa_math"])
            self.assertEqual(reused["disposition"], "reused")
            self.assertEqual(complete["completion"], reused["completion"])
            sample["workload"]["model"] = "changed decoder"
            save_result(data, sample)
            with self.assertRaisesRegex(ValueError, "input_sha256 differs"):
                measure_pair(spec, output, benchmark=bench)
            self.assertEqual(len(calls), 2)
