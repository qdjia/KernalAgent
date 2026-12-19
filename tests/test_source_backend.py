"""Execution policy counterfactuals. Fixed clocks below are not performance evidence."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4

import torch

from evaluate_feedback import workload
from kernalagent import source_backend as engine, source_task
from kernalagent.experiment import load_object, save_result
from kernalagent.pair import fingerprint
from kernalagent.source_search import next_turn, score
from kernalagent.workbench import Workbench, export_source_zip
from test_source_intake import frozen_profiler


class BackendTests(unittest.TestCase):
    def test_availability(self):
        env = dict(cuda=True, compile_api=True, backends=["inductor"], triton={"triton": "3.6"})
        for key, reason in (("cuda", "no_cuda"), ("compile_api", "no_compile_api"),
                            ("triton", "triton_missing"), ("backends", "backend_missing")):
            with self.subTest(key=key):
                self.assertEqual(engine.probe(dict(env, **{key: []}))["kind"], reason)

    def test_cost_and_quality(self):
        def decide(n, latency=.06, cost=2000, quality="stable", passed=True, graphs=1):
            record = dict(passed=passed, execution=dict(wrapper_ms=0, first_ms=cost))
            pair = dict(order=["candidate", "baseline"], execution=dict(graphs=graphs, dispatches=10),
                        binding=dict(calls_per_arm=10))
            measurement = dict(baseline_ms=.1, candidate_ms=latency, speedup=.1 / latency, pairs=[pair],
                               quality=dict(status=quality), verdict=source_task.evaluate([.1-latency]*3, .005))
            return engine.evaluate({"visible": record}, {"visible": measurement},
                                   dict(compiler=engine.policy("auto", n, 1)), score)

        self.assertEqual(decide(None)["economics"]["visible"]["break_even_calls"], 50000)
        self.assertEqual(decide(100000)["outcome"], "passed")
        for change, expected in [({"n":100}, "not_amortized"), ({"cost":5000}, "not_amortized"),
                                 ({"latency":.12}, "regression"), ({"latency":.099}, "within_noise"),
                                 ({"graphs":2}, "measurement_path_changed"), ({"passed":False}, "correctness_failed"),
                                 ({"quality":"unstable"}, "measurement_unstable")]:
            with self.subTest(change=change):
                result = decide(**({"n":100000} | change))
                self.assertEqual(result["outcome"], expected)
                self.assertIsNone(result["score"])

    def test_execution_identity_and_budget(self):
        catalog = dict(analysis={"visible":dict(complete=True, coverage=dict(kernel=dict(count=3)),
                                                repeats=1, opportunities=[])},
                       eligible=[dict(id="rewrite", origin="local_generation")])
        plan = dict(source_sha256="base", probe=dict(passed=True), compiler=engine.policy("auto", 100, 1))
        profile = [dict(name="visible", rows=[dict(id="x", operator="op", line=2, cuda_us=8)])]
        expanded = engine.expand(catalog, plan, profile)
        self.assertEqual([r["id"] for r in expanded["eligible"]], ["inductor-original","rewrite","inductor-rewrite"])
        trial = dict(candidate_id="inductor-original", outcome="within_noise", economics={}, measurements={})
        remaining, *_ = next_turn(expanded, [trial], dict(max_candidates=3,pair_budget=36,pairs_per_candidate=18), False)
        self.assertEqual([r["id"] for r in remaining], ["rewrite"])
        plan["probe"] = dict(passed=False, kind="triton_missing")
        expanded["eligible"] = remaining
        self.assertEqual(engine.expand(expanded, plan, profile)["eligible"], remaining)

    def test_alternate_input_and_previous_result(self):
        x = torch.arange(30.).reshape(5, 6)[:, ::2]
        buffer = torch.empty_like(x)

        def cached(t):
            return buffer.copy_(t + 2)

        def stale(t):
            return x + 2

        def structured(t):
            return {"i": t.int(), "mask": t > 1}

        add = lambda t: t + 2
        for base, candidate, reason in [
                (add, cached, "numeric"), (add, stale, "numeric"), (add, lambda t: t.add_(2), "mutation"),
                (structured, lambda t: dict(reversed(structured(t).items())), "structure"),
                (structured, lambda t: dict(i=t.int()+1, mask=t > 1), "exact"),
                (structured, lambda t: dict(i=t.int(), mask=t < 1), "exact"),
                (lambda t: t, lambda t: t.clone(), "alias"),
                (lambda t: t.t(), lambda t: t.t().contiguous(), "alias"), (structured, structured, None)]:
            with self.subTest(reason=reason):
                result = source_task.check_candidate(base, candidate, (x,), dict(atol=0, rtol=0), first=candidate)
                self.assertEqual(result.get("kind"), reason)
                self.assertEqual(result["passed"], reason is None)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_failed_first_call_and_unconfirmed_dispatch(self):
        def fail(x):
            raise RuntimeError("first call")

        def op(x):
            return x.sin()

        for fn, kind in [(fail, "compile"), (op, "unconfirmed")]:
            with self.subTest(kind=kind), patch("torch.compile", return_value=fn):
                check, _ = engine.prepare(op, op, (torch.arange(64., device="cuda"),), dict(rtol=0,atol=0), "id")
                self.assertEqual(check["kind"], kind)
                engine.validate_preparation(check, "id")


class Simulated:
    """Counters and costs for orchestration tests, deliberately bypasses torch.compile."""

    def __init__(self, fn):
        self.operation = fn
        self.graphs = 1
        self.calls = 5

    def fn(self, *args):
        self.calls += 1
        return self.operation(*args)


def simulated(base, candidate, inputs, settings, identity):
    check = source_task.check_candidate(base, candidate, inputs, settings, first=candidate)
    check["execution"] = dict(identity=identity, graphs=1, calls=5, kernels=1, actual="inductor",
                              wrapper_ms=1, first_ms=4, elapsed_ms=6, cache_hits=[False])
    return check, Simulated(candidate)

@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for the worker harness")
class CompilerSearchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.service = Workbench(tmp.name)
        self.profile = frozen_profiler()
        env = dict(cuda=True, compile_api=True, backends=["inductor"], triton={"simulated":"test"})
        for mock in (patch.object(engine, "environment", return_value=env),
                     patch.object(engine, "prepare", side_effect=simulated),
                     patch.object(source_task, "profile_entry", self.profile)):
            mock.start()
            self.addCleanup(mock.stop)

    def job(self, seed=72, **kwargs):
        source, spec, _ = workload("gate")
        settings = json.loads(spec)
        settings.update(samples=5, rounds=2)
        settings["scenarios"][1]["seed"] = seed
        settings["final"]["seed"] = seed+1
        uid = uuid4().hex
        with patch("kernalagent.workbench.subprocess.Popen"):
            job = self.service.submit_source(uid, "op.py", source, json.dumps(settings), "compute", "test",
                                             backend="auto", expected_calls=100000, **kwargs)
        folder = self.service.job_dir(uid)
        return self.service.run_dir(uid), job, folder / "source.py", folder / "inputs.json"

    @staticmethod
    def timer(fn, args, config, **kwargs):
        if getattr(fn, "__self__", None):
            fn.__self__.calls += config["warmup"] + config["samples"]*config["block_size"]
            return [1.] * 5
        return [2.] * 5

    def test_resume_each_committed_boundary(self):
        for name in ("probe", "plan", "choice", "check-visible", "visible-aa-candidate-1",
                     "visible-ab-compare-1", "feedback", "freeze", "check-selection", "screen", "check-final"):
            with self.subTest(name=name):
                args = self.job(max_candidates=1)
                timer = Mock(side_effect=self.timer)
                save = source_task.save_result

                def interrupt(path, record):
                    save(path, record)
                    if path.stem == name:
                        raise InterruptedError

                with patch.object(source_task, "save_result", interrupt):
                    with self.assertRaises(InterruptedError):
                        source_task.run_source(*args, measure=timer)
                source_task.run_source(*args, measure=timer)
                result = load_object(args[0] / "summary.json")
                self.assertEqual(result["selected"], "inductor-original")
                self.assertEqual((result["completed_pairs"], timer.call_count), (12, 24))
                self.assertEqual(result["compiler"]["plans"], 1)
                self.assertEqual(result["compiler"]["restarts"], int(name in {
                    "check-visible", "visible-aa-candidate-1", "visible-ab-compare-1", "check-selection"}))
                export_source_zip(args[0])

    def test_zero_budget_and_failed_final(self):
        for options in (dict(compile_budget=0), dict(pair_budget=1)):
            args = self.job(**options)
            with patch.object(engine, "probe", side_effect=AssertionError("unfunded probe")):
                source_task.run_source(*args, measure=self.timer)
            summary = load_object(args[0] / "summary.json")
            self.assertEqual(summary["compiler"]["plans"], 0)
            self.assertEqual(summary["selection"]["compiler"]["excluded"], "budget")
            export_source_zip(args[0])

        def veto(base, candidate, inputs, settings, identity):
            result, obj = simulated(base, candidate, inputs, settings, identity)
            if inputs[0].size(0) == 63:
                result = dict(passed=False, kind="numeric", reason="final mismatch",
                              execution=dict(result["execution"], actual=None))
            return result, obj

        args = self.job(max_candidates=1)
        with patch.object(engine, "prepare", side_effect=veto):
            source_task.run_source(*args, measure=self.timer)
        summary = load_object(args[0] / "summary.json")
        self.assertEqual(summary["final_validation"]["status"], "failed")
        self.assertFalse(summary["recommended"])
        self.assertNotIn("deployment", summary)
        export_source_zip(args[0])

    def test_hidden_scope_and_model_reservation(self):
        from kernalagent.model_api import ModelReply

        snapshots = []
        for seed in [72, 457]:
            args = self.job(seed, model_proposal=True)
            requests = []

            class Backend:
                source = "scripted"

                def complete(self, role, settings, prompt, payload):
                    requests.append(payload)
                    return ModelReply("{}", {})

            with patch.object(source_task, "ChatBackend", Backend):
                source_task.run_source(*args, measure=self.timer)
            result = load_object(args[0] / "summary.json")
            self.assertEqual(len(requests), 1)
            self.assertEqual(result["compiler"]["plans"], 1)
            snapshots.append((requests, result["freeze"]["shortlist"], result["freeze"]["stop"],
                              [r["candidate_id"] for r in result["feedback"]]))
        self.assertEqual(*snapshots)

    def test_resealed_evidence(self):
        args = self.job(max_candidates=1)
        source_task.run_source(*args, measure=self.timer)
        directory = args[0]
        for relative, keys, value in [
            ("deployment.json", "config.mode", "other"), ("deployment.json","candidate_id","changed"),
            ("plan.json","compiler.config.fullgraph",False), ("plan.json","compiler.config.dynamic",True),
            ("plan.json","compiler.config.backend","eager"), ("plan.json","inputs_sha256","changed"),
            ("trials/01/check-visible.json","execution.actual","eager"),
            ("trials/01/check-visible.json","execution.identity","wrong"),
            ("trials/01/check-visible.json","execution.first_ms",None),
            ("trials/01/pairs/visible-ab-compare-1.json","binding.execution_id","wrong"),
            ("trials/01/attempt.json","candidate_sha256","wrong"),
            ("trials/01/attempt.json","economics.visible.break_even_calls",1),
            ("check-final.json","check.execution.graphs",2)]:
            with self.subTest(field=keys):
                path = directory / relative
                raw = path.read_bytes()
                record = json.loads(raw)
                target = record.get("result", record)
                *steps, last = keys.split(".")
                for key in steps:
                    target = target[key]
                target[last] = value
                if "result" in record:
                    record["sha256"] = fingerprint(record["result"])
                    if relative == "plan.json":
                        record["identity"] = record["sha256"]
                save_result(path, record)
                with self.assertRaises(ValueError):
                    export_source_zip(directory)
                with self.assertRaises(ValueError), patch.object(engine, "prepare", side_effect=AssertionError):
                    source_task.run_source(*args, measure=Mock(side_effect=AssertionError))
                path.write_bytes(raw)
