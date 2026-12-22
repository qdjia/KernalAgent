import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from kernalagent.capture.attention_input import pack_tensor
from kernalagent.agent.decision import CallJournal
from kernalagent.agent.model_api import ModelReply, model_settings
from kernalagent.evidence.portfolio import sha256
from kernalagent.optimization.proposals import apply_proposal, propose, visible_evidence
from kernalagent.capture.replay import captured_digests
from kernalagent.runtime.inputs import checked_call, measure_entry
from kernalagent.agent.runner import run_source_search
from kernalagent.agent.search import search
from kernalagent.runtime.trials import trial_pairs
from kernalagent.runtime.trials import check_candidate

try:
    import torch
except ImportError:
    torch = None

SOURCE = "import torch\n\ndef entry(x, up):\n    gate = x * torch.sigmoid(x)\n    return gate * up\n"
FACT = {"id": "shown/op-1", "line": 4, "cuda_us": 10}
PATCH = {"start_line": 4, "end_line": 5, "replacement": "return torch.nn.functional.silu(x) * up",
         "hypothesis": "Remove a temporary tensor.", "fact_ids": [FACT["id"]]}
EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
EDITS = {
    "gelu_tanh": (9, 9, "    return x * math.sqrt(2.0)"),
    "rope_query": (16, 17, "rotated = rotate_half(q)\nreturn torch.addcmul(q, cos, rotated * sin)"),
    "centered_energy": (5, 7, "mean_val = x.mean(dim=-1, keepdim=True)\nreturn ((x + 64.0 - mean_val) ** 2).mean(dim=-1)"),
    "relu6": (6, 6, "return torch.clamp(x, 0, 6)"),
    "logit_softcap": (5, 6, "scaled = torch.div(logits, 20.0, out=None)\nreturn torch.mul(torch.tanh(scaled), 20.0)"),
}


def example_path(name):
    folder = "source-proposal-quality" if name == "logit_softcap" else "source-generalization"
    return EXAMPLES / folder / name


def example(name):
    source = example_path(name).with_suffix(".py").read_text(encoding="utf-8")
    start, end, text = EDITS[name]
    reply = dict(PATCH, start_line=start, end_line=end, replacement=text)
    return reply, source, {FACT["id"]: dict(FACT, line=start)}


class ProposalTests(unittest.TestCase):
    def test_helper_retention_checks_the_last_definition(self):
        allowed = "def helper(x):\n    return x + 1\n"
        unsupported = "def helper(x):\n    return x + 2 if x else -1\n"
        entry = "def entry(x):\n    return helper(x) * 1.0\n"
        facts = {"shown/op": {"line": 6}}
        patch = {"start_line": 6, "end_line": 6, "replacement": "return helper(x)",
                 "hypothesis": "Remove a redundant multiply.", "fact_ids": ["shown/op"]}
        with self.assertRaisesRegex(ValueError, "helper"):
            apply_proposal(allowed + unsupported + entry, "entry", patch, facts)
        code = apply_proposal(unsupported + allowed + entry, "entry", patch, facts)
        self.assertTrue(code.startswith(unsupported + allowed))

    def test_division_contract(self):
        reply, source, facts = example("logit_softcap")
        with self.assertRaisesRegex(ValueError, "unsupported call: torch.div"):
            apply_proposal(source, "logit_softcap", reply, facts, strategy="legacy")
        self.assertIn("torch.div(logits, 20.0, out=None)", apply_proposal(source, "logit_softcap", reply, facts))
        rejected = dict(reply, replacement=reply["replacement"].replace("out=None", "out_dtype=torch.float16"))
        for edit in (rejected, {**reply, "replacement": reply["replacement"].replace("out=None", "out=logits")},
                     {**reply, "replacement": reply["replacement"].replace("out=None", "rounding_mode='trunc'")}):
            with self.assertRaisesRegex(ValueError, "unsupported torch.div arguments.*a / b"):
                apply_proposal(source, "logit_softcap", edit, facts)

    def test_revision_receives_only_visible_failure_evidence(self):
        for name in ("logit_softcap", "centered_energy", "relu6"):
            with self.subTest(entry=name), tempfile.TemporaryDirectory() as temp:
                reply, source, facts = example(name)
                plan = {"holdouts": ["held_out"], "strategy": "contextual", "frozen": None}
                layouts = {"visible": [{"shape": [8], "dtype": "float32"}]}
                previous = {"candidate_sha256": None, "correctness": {"held_out": {"reason": "private"}},
                            "measurements": {}}
                if name == "logit_softcap":
                    reply["replacement"] = reply["replacement"].replace("out=None", "out_dtype=torch.float16")
                elif name == "centered_energy":
                    previous["correctness"]["visible"] = {"passed": False, "reason": "Greatest absolute difference: 4096"}
                else:
                    code = apply_proposal(source, name, reply, facts)
                    previous["candidate_sha256"] = hashlib.sha256(code.encode()).hexdigest()
                    timing = {"verdict": "within_noise", "deltas_ms": [0.1, -0.1], "threshold_ms": 0.2}
                    previous["measurements"] = {"visible": timing, "held_out": dict(timing, verdict="private")}
                requests = []

                class Backend:
                    source = "scripted"

                    def complete(self, role, settings, prompt, payload):
                        requests.append((prompt, payload))
                        revised = "scaled = torch.div(logits.float(), 20.0)\nreturn torch.tanh(scaled) * 20.0"
                        if name == "logit_softcap" and len(requests) == 2:
                            return ModelReply(json.dumps(dict(reply, replacement=revised)), {})
                        # Whitespace changes and a different explanation still apply the same code.
                        patch = {**reply, "replacement": "    " + reply["replacement"],
                                 "hypothesis": "Use the same operator sequence."} if name == "relu6" and len(requests) == 2 else reply
                        return ModelReply(json.dumps(patch), {})

                journal = CallJournal(Path(temp) / "calls.sqlite3", name)
                settings = model_settings("planner", planner_calls=2)
                backend = Backend()
                first = propose(source, name, "preserve the output", [], [], "proposal-1", plan, facts, layouts,
                                journal, settings, 1, backend)
                second = propose(source, name, "preserve the output", [previous], [first], "proposal-2", plan, facts, layouts,
                                 journal, settings, 2, backend)
                prompt, payload = requests[1]
                self.assertEqual(second["revision_feedback"], payload["previous_attempts"])
                feedback, = payload["previous_attempts"]
                self.assertNotIn("outcome", feedback)
                self.assertTrue(all(hidden not in json.dumps(payload) for hidden in ("held_out", "private")))
                self.assertIn("reduction axes and broadcasting", prompt)
                self.assertEqual(feedback["edit_lines"], [reply["start_line"], reply["end_line"]])
                if name == "logit_softcap":
                    self.assertIn("unsupported torch.div arguments", feedback["rejection"])
                    self.assertIsNotNone(second["proposal"])
                elif name == "centered_energy":
                    self.assertIn("Greatest absolute difference", feedback["correctness"]["visible"]["reason"])
                    self.assertEqual(feedback["performance"], {})
                else:
                    visible = feedback["performance"]["visible"]
                    observed = previous["measurements"]["visible"]
                    self.assertEqual(visible["deltas_ms"], observed["deltas_ms"])
                    self.assertEqual(visible["threshold_ms"], observed["threshold_ms"])
                    self.assertIn("Whole entry", feedback["timing_scope"])
                    self.assertEqual(second["audit"]["detail"], "revision repeated the previous proposal")

    def test_indentation_and_helper_boundary(self):
        reply, source, facts = example("gelu_tanh")
        with self.assertRaisesRegex(ValueError, "unexpected indent"):
            apply_proposal(source, "gelu_tanh", reply, facts, strategy="legacy")
        with self.assertRaisesRegex(ValueError, "unsupported call: math.sqrt"):
            apply_proposal(source, "gelu_tanh", reply, facts)
        valid = dict(reply, replacement="    return (\n        torch.nn.functional.gelu(x, approximate='tanh')\n    )")
        code = apply_proposal(source, "gelu_tanh", valid, facts)
        self.assertIn("\n        torch.nn.functional.gelu", code)
        with self.assertRaisesRegex(ValueError, "replacement syntax"):
            apply_proposal(source, "gelu_tanh", dict(valid, replacement="    return ("), facts)
        reply, source, facts = example("rope_query")
        with self.assertRaisesRegex(ValueError, "rotate_half"):
            apply_proposal(source, "rope_query", reply, facts, strategy="legacy")
        code = apply_proposal(source, "rope_query", reply, facts)
        self.assertEqual(code.split("def rope_query")[0], source.split("def rope_query")[0])
        for text in ("rotated = rotate_half(cos)\nreturn rotated",
                     "rotated = rotate_half(q)\nreturn rotate_half(q)"):
            with self.assertRaisesRegex(ValueError, "rotate_half"):
                apply_proposal(source, "rope_query", dict(reply, replacement=text), facts)

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA required")
    def test_semantic_errors_use_no_cuda_pairs(self):
        for name in ("centered_energy", "rope_query", "logit_softcap"):
            reply, source, _ = example(name)
            spec = example_path(name).with_suffix(".json")
            holdout = "held_out" if name == "centered_energy" else "decode"
            messages = []

            class Backend:
                source = "scripted"

                def complete(self, role, settings, prompt, payload):
                    messages.append(payload)
                    cites = [row["id"] for row in payload["hotspots"] if reply["start_line"] <= row["line"] <= reply["end_line"]]
                    return ModelReply(json.dumps(dict(reply, fact_ids=cites)), {})

            with self.subTest(entry=name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                path = root / "entry.py"
                path.write_bytes(source.encode())
                job = {"run_id": "test", "entry": name, "mode": "planner", "goal": "keep semantics",
                       "source_sha256": sha256(path), "inputs_sha256": sha256(spec), "filename": path.name,
                       "max_candidates": 1, "budget": 18, "proposal": {"holdouts": [holdout], "frozen": None, "filename": path.name,
                                                                       "strategy": "contextual"}}
                measure = Mock()
                run_source_search(root / "run", job, path, spec, measure=measure, backend=Backend())
                summary = json.loads((root / "run" / "summary.json").read_bytes())
                trial, = summary["attempts"]
                self.assertEqual(trial["outcome"], "correctness_failed")
                self.assertFalse(trial["correctness"][holdout]["passed"])
                if name == "logit_softcap":
                    self.assertIn("torch.float32 != torch.float16", trial["correctness"]["prefill"]["reason"])
                self.assertEqual(summary["remaining_budget"], 18)
                measure.assert_not_called()
                payload, = messages
                self.assertEqual(set(payload["input_layouts"]) & {holdout}, set())
                self.assertTrue(payload["entry_flow"])
                self.assertEqual(bool(payload["retained_helpers"]), name == "rope_query")

    @unittest.skipIf(torch is None, "PyTorch required")
    def test_baseline_execution_error_remains_a_task_error(self):
        def baseline():
            raise RuntimeError("baseline failed")

        with self.assertRaisesRegex(RuntimeError, "baseline failed"):
            check_candidate(baseline, Mock(), (), {})

    def test_patch_boundaries_and_operation_contract(self):
        facts = {FACT["id"]: FACT}
        changed = apply_proposal(SOURCE, "entry", PATCH, facts)
        self.assertEqual(changed.splitlines()[:3], SOURCE.splitlines()[:3])
        for patch in ({**PATCH, "start_line": 3}, {**PATCH, "replacement": "return open(x)"},
                      {**PATCH, "replacement": "return torch.nn.functional.silu(x.__dict__)"},
                      {**PATCH, "fact_ids": ["hidden/op-1"]}):
            with self.assertRaises(ValueError):
                apply_proposal(SOURCE, "entry", patch, facts)

    def test_invalid_proposal_is_revised_without_exposing_holdout(self):
        calls = []

        class Backend:
            source = "scripted"

            def complete(self, role, settings, prompt, payload):
                calls.append(payload)
                reply = {**PATCH, "replacement": "return ("} if len(calls) == 1 else PATCH
                return ModelReply(json.dumps(reply), {})

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan = {"holdouts": ["hidden"], "frozen": None, "strategy": "contextual"}
            spec = {"scenarios": [{"name": "shown", "args": [{"shape": [32]}]},
                                  {"name": "hidden", "args": [{"shape": [86753]}]}]}
            profiles = [{"name": "shown", "rows": [FACT]}, {"name": "hidden", "rows": [{**FACT, "id": "hidden/op-1"}]}]
            facts, layouts = visible_evidence(profiles, spec, plan["holdouts"])
            journal = CallJournal(root / "calls.sqlite3", "test")
            model = model_settings("planner")
            backend = Backend()
            verified = []

            def choose(slot, previous, choices, turn):
                return propose(SOURCE, "entry", "lower latency", previous, choices, slot, plan, facts, layouts, journal, model, turn, backend)

            def attempt(folder, candidate, update):
                patch = candidate["proposal"]
                if patch:
                    verified.append(apply_proposal(SOURCE, "entry", patch, facts))
                return {"candidate_id": candidate["id"], "candidate_sha256": None, "correctness": {}, "measurements": {},
                        "score": 2 if patch else None, "outcome": "passed" if patch else "proposal_rejected"}

            result = search(root, {"eligible": [{"id": "proposal-1"}, {"id": "proposal-2"}]},
                            {"pair_budget": 12, "pairs_per_candidate": 6, "max_candidates": 2}, model, "test", "plan",
                            journal, attempt, lambda *_: None, backend=backend, propose_candidate=choose)
        self.assertEqual(len(verified), 1)
        self.assertEqual(result["selected"], "proposal-2")
        self.assertEqual(result["remaining_budget"], 12)
        self.assertIn("replacement syntax", calls[1]["previous_attempts"][0]["rejection"])
        self.assertNotIn("86753", json.dumps(calls))
        self.assertNotIn("hidden/op-1", json.dumps(calls))

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA required")
    def test_cuda_revision_validates_and_times_original_inputs(self):
        for replacement, reason, failed_base in (
            ("return torch.addcmul(base, delta, gain, out=base)", "entry mutated an input tensor", 7),
            ("return base + delta * gain + 1 / 0", "ZeroDivisionError: division by zero", 1),
        ):
            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                source, spec = root / "source.py", root / "inputs.json"
                source.write_bytes(b"import torch\n\ndef entry(base, delta, gain):\n    return base + delta * gain\n")
                scenarios = []
                for name, shape in (("shown", (2, 3)), ("hidden", (3, 4))):
                    values = [torch.full(shape, value, dtype=torch.float32).T for value in (1, 2, 3)]
                    scenarios.append({"name": name, "capture": {
                        "format": "operator_replay_v1", "args": [{"tensor": pack_tensor(value)} for value in values],
                        "output": pack_tensor(values[0] + values[1] * values[2]),
                        "workload": {"model": "residual-fixture", "revision": "test", "stage": "fixture", "layer": 0,
                                     "upstream_symbol": "fixture.entry", "upstream_url": "https://example.com/fixture.py",
                                     "prompt_source": "fixture", "source_sha256": sha256(source)},
                    }})
                spec.write_text(json.dumps({"rounds": 2, "warmup": 2, "samples": 5, "block_size": 2,
                                            "scenarios": scenarios}), encoding="utf-8")
                job = {"run_id": "revision", "entry": "entry", "source_sha256": sha256(source),
                       "inputs_sha256": sha256(spec), "mode": "rules", "goal": "fuse residual update",
                       "filename": "source.py", "max_candidates": 2, "budget": 12,
                       "proposal": {"holdouts": ["hidden"], "frozen": None, "filename": "source.py", "strategy": "contextual"}}
                calls, failed, checked = [], [], {}
                measurement_calls = 0

                class Backend:
                    source = "scripted"

                    def complete(self, role, settings, prompt, payload):
                        calls.append(payload)
                        reply = {"start_line": 4, "end_line": 4,
                                 "replacement": replacement if len(calls) == 1 else "return torch.addcmul(base, delta, gain)",
                                 "hypothesis": "Fuse the residual into one PyTorch operation.",
                                 "fact_ids": [payload["hotspots"][0]["id"]]}
                        return ModelReply(json.dumps(reply), {})

                def observe_check(function, inputs):
                    path = Path(function.__code__.co_filename)
                    try:
                        output = checked_call(function, inputs)
                    except (ValueError, ZeroDivisionError):
                        if path.parent.name == "01":
                            failed.append(inputs)
                        raise
                    if path.parent.name == "02" and path.name == "candidate.py":
                        original = next(case["capture"]["args"] for case in scenarios
                                        if case["capture"]["args"][0]["tensor"]["shape"] == list(inputs[0].shape))
                        self.assertEqual([{"tensor": pack_tensor(arg)} for arg in inputs], original)
                        self.assertTrue(all(inputs is not previous for previous in failed))
                    checked.setdefault(id(inputs), {})[path.name] = output[1][0, 0].item()
                    return output

                def measure(function, inputs, settings):
                    nonlocal measurement_calls
                    self.assertEqual(checked[id(inputs)], {"original.py": 7, "candidate.py": 7})
                    measurement_calls += 1
                    return measure_entry(function, inputs, settings)

                run = root / "run"
                with patch("kernalagent.runtime.trials.checked_call", side_effect=observe_check):
                    run_source_search(run, job, source, spec, measure=measure, backend=Backend())
                summary = json.loads((run / "summary.json").read_bytes())
                first, second = summary["attempts"]
                self.assertEqual([trial["candidate_id"] for trial in (first, second)], ["proposal-1", "proposal-2"])
                self.assertEqual(first["outcome"], "correctness_failed")
                self.assertEqual(len(failed), 2)
                self.assertEqual([inputs[0][0, 0].item() for inputs in failed], [failed_base] * 2)
                self.assertEqual(trial_pairs(first), [])
                self.assertFalse(list((run / first["folder"]).glob("pairs/*.json")))
                self.assertEqual(len(calls), 2)
                self.assertIn(reason, calls[1]["previous_attempts"][0]["correctness"]["shown"]["reason"])
                self.assertEqual([check["max_abs_error"] for check in second["correctness"].values()], [0, 0])
                self.assertEqual(measurement_calls, 24)
                for case in summary["inputs"]["scenarios"]:
                    pairs = second["measurements"][case["name"]]["pairs"]
                    self.assertEqual(len(pairs), 6)
                    for pair in pairs:
                        record = json.loads((run / pair["evidence"]).read_bytes())["result"]
                        self.assertEqual(record["binding"]["input_sha256"], captured_digests(case))
                self.assertEqual(summary["inputs_sha256"], sha256(spec))
                self.assertEqual(summary["completed_pairs"], 12)
                self.assertEqual(summary["remaining_budget"], 0)
                print(f"{torch.cuda.get_device_name()}: {first['correctness']['shown']['reason']}; "
                      f"base after rejection={failed_base}; revision baseline=candidate=7; "
                      f"pairs={len(trial_pairs(first))}+{summary['completed_pairs']}; "
                      f"budget={summary['limits']['pair_budget']}->{summary['remaining_budget']}")
