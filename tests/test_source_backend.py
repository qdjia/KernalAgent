"""Execution policy counterfactuals. Fixed clocks below are not performance evidence."""

import io
import json
import sys
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from importlib.util import find_spec
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4

import torch

from evaluate_feedback import workload
from kernalagent import main, source_runtime
from kernalagent import source_backend as engine, source_deployment as deployment, source_task
from kernalagent.experiment import load_object, save_result
from kernalagent.pair import fingerprint
from kernalagent.source_search import next_turn, score
from kernalagent.workbench import Workbench, export_source_zip
from test_source_intake import frozen_profiler


def cli_reply(action, reply, *args):
    def run(cmd, **kwargs):
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, int):
            return subprocess.CompletedProcess(cmd, reply)
        Path(cmd[-1]).write_bytes(reply if isinstance(reply, bytes) else json.dumps(reply).encode())
        return subprocess.CompletedProcess(cmd, 0)

    out, err = io.StringIO(), io.StringIO()
    with (patch.object(subprocess, "run", run), patch.object(sys, "argv", ["ka", "optimize", action, *args]),
          redirect_stdout(out), redirect_stderr(err)):
        status = main()
    return status, json.loads(out.getvalue()), err.getvalue()


class BackendTests(unittest.TestCase):
    def test_probe_protocol(self):
        env = dict(cuda=True, compile_api=True, backends=["inductor"], triton={"triton": "test"})
        x = torch.randn(8)
        op = lambda a, b: a+b
        check, _ = simulated(op, op, (x, x), dict(rtol=1e-5, atol=1e-6), "probe")
        good = dict(check=check, device="simulated", environment=env)
        self.assertEqual(cli_reply("probe", good), (0, good, ""))
        for reply in (subprocess.TimeoutExpired("child", 180), 7, b"broken", {}, {"check":{"passed":True}},
                      dict(failure="timeout", passed=True), dict(failure="unknown"), dict(good, passed=False),
                      dict(good, check=dict(check, passed=1)), dict(good, check=dict(check, execution=[])),
                      dict(check=dict(passed=False, kind="no_cuda", reason="no_cuda")),
                      *(json.dumps(good).replace('"simulated"', token).encode()
                        for token in ('NaN','Infinity','-Infinity','1e500'))):
            with self.subTest(reply=reply):
                status, payload, stderr = cli_reply("probe", reply)
                self.assertEqual((status, stderr), (1, ""))
                self.assertIs(payload["check"]["passed"], False)
                self.assertTrue(payload["check"]["kind"])

    @unittest.skipUnless(torch.cuda.is_available() and find_spec("triton"), "CUDA compiler required")
    def test_deployment_child_mismatch(self):
        settings = dict(rtol=.001, atol=.0001, scenarios=[
            dict(name="visible", seed=7, args=[dict(dtype="float32", shape=[256])])])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "original.py").write_text("def op(x): return x + 1")
            (path / "candidate.py").write_text("def op(x): return x + 2")
            record = engine.launch(path, "op", settings)
            self.assertEqual(record.get("failure"), "semantic", record)
            self.assertEqual((record["kind"], record["scenario"]), ("numeric", "visible"))

    def test_alternate_holdout_collision(self):
        from kernalagent.source_intake import commitments
        from kernalagent.source_runtime import alternatives, inputs_for, validation_case, witness_plan

        for seeds, dtype, size in [((7, 11, 334457), "float32", 128), ((2, 3, 4), "bool", 3), ((8, 15, 42), "float32", 256)]:
            with self.subTest(dtype=dtype):
                cases = [dict(name=name, seed=seed, args=[dict(dtype=dtype, shape=[size])])
                         for name, seed in zip(("visible", "selection", "final"), seeds)]
                settings = dict(scenarios=cases[:2], final=cases[-1])
                digests = commitments(settings)
                plan = witness_plan(settings, digests)
                self.assertEqual(plan, witness_plan(settings, digests))
                self.assertEqual(plan, witness_plan(settings, digests, sealed=plan))
                samples = [inputs_for(case, "cpu")[0] for case in cases]
                reserved = [sample[0] for sample in samples]
                for case, sample in zip(cases, samples):
                    planned = validation_case(dict(alternates=plan), case)
                    _, changed = next(alternatives(sample, planned))
                    self.assertFalse(any(torch.equal(changed[0], x) for x in reserved))
                    reserved.append(changed[0])
                plan["visible"][0]["digest"] = digests["final"][0]
                with self.assertRaises(ValueError):
                    witness_plan(settings, digests, sealed=plan)

    def test_small_domain_and_wide_signature(self):
        from kernalagent.source_runtime import alternatives, inputs_for, validation_case, witness_plan
        from kernalagent.source_intake import commitments

        cases = [dict(name=name, seed=seed, args=[dict(scalar=2), dict(dtype="int64", high=1, shape=[2]),
                 dict(dtype="bool", shape=[2], layout="strided")])
                 for name, seed in zip(("visible", "selection", "final"), (2, 3, 4))]
        settings = dict(scenarios=cases[:2], final=cases[-1])
        plan = dict(alternates=witness_plan(settings, commitments(settings)))
        for case in cases:
            inputs = inputs_for(case, "cpu")[0]
            planned = validation_case(plan, case)
            op = lambda s, i, m: m.clone()
            check = source_task.check_candidate(op, op, inputs, dict(case=planned, rtol=0, atol=0), first=op)
            if check["passed"]:
                index, changed = next(alternatives(inputs, planned))
                self.assertEqual((index, changed[index].stride()), (2, (2,)))
                self.assertIs(changed[1], inputs[1])
            else:
                self.assertEqual(check["kind"], "insufficient")
        self.assertEqual(sum(map(len, plan["alternates"].values())), 1)
        args = tuple(torch.randn(3) for _ in range(9))
        wrong = lambda *xs: sum(xs[:8]) + args[8]
        check = source_task.check_candidate(lambda *xs: sum(xs), wrong, args,
                                            dict(case=dict(args=[{}]*9), atol=0, rtol=0), first=wrong)
        self.assertEqual(check["kind"], "insufficient")
        self.assertIn("8/9", check["reason"])

    def test_child_transport(self):
        from kernalagent.source_deployment import isolated

        for output in (None, b"invalid", b"{}", b"[]"):
            def run(cmd, **kwargs):
                if output is not None:
                    Path(cmd[-1]).write_bytes(output)
                return subprocess.CompletedProcess(cmd, 0)
            with patch.object(subprocess, "run", run):
                self.assertEqual(isolated("measure", {}), dict(failure="invalid_response"))
        with patch.object(subprocess, "run", side_effect=subprocess.TimeoutExpired("worker", 180)):
            self.assertEqual(isolated("measure", {}), dict(failure="timeout"))
        with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 7)):
            self.assertEqual(isolated("measure", {}), dict(failure="child_error", exit_code=7))

    def test_availability(self):
        env = dict(cuda=True, compile_api=True, backends=["inductor"], triton={"triton": "3.6"})
        for key, reason in (("cuda", "no_cuda"), ("compile_api", "no_compile_api"),
                            ("triton", "triton_missing"), ("backends", "backend_missing")):
            with self.subTest(key=key):
                self.assertEqual(engine.probe(dict(env, **{key: []}))["kind"], reason)
        dll = OSError()
        dll.winerror = 623
        for error, kind in [(dll, "dll_load"), (ImportError(), "toolchain"), (RuntimeError(), "cuda_runtime")]:
            with self.subTest(kind=kind), patch.object(engine, "environment", side_effect=error):
                self.assertEqual(engine.diagnostics()["check"]["kind"], kind)

    def test_cost_and_quality(self):
        def decide(n, latency=.06, cost=2000.06, quality="stable", passed=True, graphs=1):
            record = dict(passed=passed, execution=dict(wrapper_ms=0, first_ms=cost))
            pair = dict(order=["candidate", "baseline"], execution=dict(graphs=graphs, dispatches=10),
                        binding=dict(calls_per_arm=10))
            measurement = dict(baseline_ms=.1, candidate_ms=latency, speedup=.1 / latency, pairs=[pair],
                               quality=dict(status=quality), verdict=source_task.evaluate([.1-latency]*3, .005))
            return engine.evaluate({"visible": record}, {"visible": measurement},
                                   dict(compiler=engine.policy("auto", n, 1)), score)

        self.assertEqual(decide(None)["economics"]["visible"]["break_even_calls"], 50000)
        self.assertEqual(decide(None)["economics"]["visible"]["profitable_calls"], 50001)
        for n in (1, 10, 100, 50000, 50001, 1000000):
            result = decide(n)
            self.assertEqual(result["outcome"], "passed" if n > 50000 else "not_amortized")
            self.assertAlmostEqual(result["economics"]["visible"]["candidate_total_ms"], 2000.06+(n-1)*.06)
        self.assertEqual(decide(100, cost=None)["outcome"], "insufficient")
        self.assertIsNone(engine.estimate(1, 1, 1, eager_first=1, compiled_first=1, wrapper=0)["profitable_calls"])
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

    def test_study_run_binding(self):
        from evaluate_backend import SLOTS, assignment, runs

        schedule = [dict(rotation=r, group=g, run_id=uuid4().hex) for r, g in SLOTS]
        plan = dict(version=2, environment=dict(torch="test"), runtime=dict(device="test"), schedule=schedule)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for r, g in SLOTS:
                save_result(root / str(r) / str(g) / "run.json", assignment(plan, r, g))
            self.assertEqual(len(list(runs(root, plan))), len(SLOTS))
            first = assignment(plan, 0, 0)
            for change in (first, dict(run_id=first["run_id"]), dict(runtime=dict(device="other")),
                           dict(environment={}), dict(group=2), dict(rotation=2)):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    save_result(root / "1/0/run.json", assignment(plan, 1, 0) | change)
                    list(runs(root, plan))

    def test_stale_reduction(self):
        x = torch.arange(1, 10, dtype=torch.float32)
        saved = x.clone()

        def wrong(value):
            return saved.amax()

        check = source_task.check_candidate(torch.amax, wrong, (x,), dict(rtol=0, atol=0), first=wrong)
        self.assertFalse(check["passed"])
        self.assertEqual(check["kind"], "numeric")

    def test_alternates(self):
        from kernalagent.source_runtime import alternatives

        def check(op, args, candidate=None, case=None):
            return source_task.check_candidate(op, candidate or op, args, dict(rtol=0, atol=0, case=case),
                                               first=candidate or op)

        for x in (torch.tensor([.5]), torch.ones(8), torch.ones(4, 6)[:, ::2], torch.tensor([True, False])):
            with self.subTest(x=x):
                self.assertTrue(check(torch.clone, (x,))["passed"])
                self.assertEqual(next(alternatives((x,), None))[1][0].stride(), x.stride())
        x, ix = torch.arange(5.), torch.tensor([4, 0])
        args = (x, ix)
        case = dict(args=[{}, dict(high=5)])
        base = lambda a, i: a[i]
        self.assertEqual(len(check(base, args, case=case)["witnesses"]), 2)
        self.assertEqual(check(base, args, lambda a, i: a[ix], case)["kind"], "numeric")
        self.assertEqual(check(torch.clone, (ix*0,), case=dict(args=[dict(high=1)]))["kind"], "insufficient")
        self.assertEqual(check(torch.zeros_like, (x,))["kind"], "insufficient")

    def test_deployment_cost(self):
        from kernalagent.source_deployment import assessment, CACHES

        spec = dict(runtime={}, environment={}, scenarios=["a", "b"], expected_calls=100)
        row = dict(dispatches=100, inputs=["x"], first=dict(eager_ms=2,compiled_ms=50,error=0),
                   remaining=dict(eager_ms=198,compiled_ms=99,error=0))
        record = dict(runtime={}, environment={}, graphs=2, cache_hits=[True, False], calls=100,
                      rows=dict.fromkeys(spec["scenarios"], row), wrapper_ms=102)
        for state in ("empty", "populated", "unknown"):
            record["caches"] = dict.fromkeys(CACHES, state)
            for n in (None, 1, 100, 101):
                spec["expected_calls"] = n
                observed = assessment(record, spec, {"a":["x"],"b":["x"]}, contract=8)
                self.assertEqual((observed["eager_ms"], observed["compiled_ms"]), (400,400))
                self.assertEqual(observed["estimate"]["profitable_calls"], 101)
                self.assertEqual(observed["scope"] == "same_cache_estimate", n == 101 and state != "unknown")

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
        self.calls = 0

    def fn(self, *args):
        self.calls += 1
        return self.operation(*args)


def simulated(base, candidate, inputs, settings, identity):
    check = source_task.check_candidate(base, candidate, inputs, settings, first=candidate)
    check["execution"] = dict(identity=identity, graphs=1, calls=engine.validation_calls(check), kernels=1, actual="inductor",
                              wrapper_ms=1, first_ms=4, elapsed_ms=6, cache_hits=[False])
    return check, Simulated(candidate)

@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for the worker harness")
class CompilerSearchTests(unittest.TestCase):
    def test_restart_history_cannot_override_veto(self):
        args = self.job(max_candidates=1, rounds=3)
        source_task.run_source(*args, measure=self.timer)
        directory = args[0]
        summary = load_object(directory / "summary.json")
        self.assertTrue(summary["recommended"])
        check = summary["correctness"]["visible"]
        case = summary["inputs"]["scenarios"][0]
        folder = directory / "trials/01"
        identity = check["execution"]["identity"]
        for _ in range(2):
            engine.record_restart(folder, case, check, identity)
        failed = dict(passed=False, reason="wrong output", kind="numeric",
                      execution=dict(check["execution"], actual=None, kernels=None))
        engine.record_restart(folder, case, failed, identity)
        engine.record_restart(folder, case, check, identity)
        plan = load_object(directory / "plan.json")["result"]
        summary["compiler"] = engine.accounting(plan, summary, [check, check, failed, check])
        save_result(directory / "summary.json", summary)
        with self.assertRaisesRegex(ValueError, "contradicts sealed"):
            export_source_zip(directory)
        with self.assertRaisesRegex(ValueError, "contradicts sealed"):
            source_task.run_source(*args, measure=Mock(side_effect=AssertionError))
        self.launch.assert_called_once()
        file = folder / "restart-visible-2.json"
        record = load_object(file)
        save_result(file, dict(record, identity="other"))
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            export_source_zip(directory)
        file.unlink()
        with self.assertRaisesRegex(ValueError, "non-contiguous"):
            export_source_zip(directory)

    def test_checks_precede_publication(self):
        from kernalagent import source_search

        for step in ("accounting", "verify_search", "final", "restart"):
            with self.subTest(step=step):
                args = self.job(max_candidates=1)
                directory = args[0]
                save = source_task.save_result

                def corrupt(path, record):
                    save(path, record)
                    if step == "final" and path.stem == "check-final":
                        record["result"]["check"]["passed"] = False
                        record["sha256"] = fingerprint(record["result"])
                        save(path, record)
                    if step == "restart" and path.stem == "check-visible":
                        invalid = deepcopy(record["result"])
                        invalid["witnesses"][0]["index"] = 1
                        save(path.with_name("restart-visible-0.json"),
                             dict(identity=fingerprint([record["identity"], 0]), result=invalid, sha256=fingerprint(invalid)))

                owner = engine if step == "accounting" else source_search
                target = step if step in ("accounting","verify_search") else "verify_search"
                with (patch.object(source_task, "save_result", corrupt),
                      patch.object(owner, target, side_effect=ValueError if step == target else getattr(owner, target)),
                      self.assertRaises(ValueError)):
                    source_task.run_source(*args, measure=self.timer)
                for name in ("summary.json","deployment.json","candidate.py","patch.diff"):
                    self.assertFalse((directory / name).exists())
                self.assertTrue((directory / "trials/01/candidate.py").exists())

    def test_rebuild_identity_and_protocol(self):
        args = self.job(max_candidates=1)
        source_task.run_source(*args, measure=self.timer)
        archive = args[0].parent / "task.zip"
        archive.write_bytes(export_source_zip(args[0]))
        plan = load_object(args[0] / "plan.json")["result"]
        spec = load_object(args[0] / "deployment.json")
        batch = dict(compiled_ms=1, eager_ms=2, error=0)
        rows = {k:dict(inputs=plan["input_digests"][k], dispatches=100, first=batch, remaining=batch,
                       validation=dict(calls=100, elapsed_ms=5, max_abs_error=0)) for k in spec["scenarios"]}
        self.launch.return_value = dict(runtime=spec["runtime"], environment=spec["environment"], wrapper_ms=5,
            caches=dict.fromkeys(deployment.CACHES, "empty"), calls=100, graphs=1, cache_hits=[False],
            sampled=list(deployment.SAMPLED), rows=rows)
        request = dict(settings=load_object(args[0] / "summary.json")["inputs"])
        raw = self.launch.return_value
        deployment.validate_reply("measure", request, raw, plan)
        for key in ("dispatches", "validation", "inputs", "remaining"):
            invalid = deepcopy(raw)
            del invalid["rows"]["visible"][key]
            with self.subTest(key=key), self.assertRaises((ValueError, KeyError)):
                deployment.validate_reply("measure", request, invalid, plan)
        good = engine.rebuild(archive)
        self.assertEqual(cli_reply("rebuild", good, str(archive)), (0, good, ""))
        partial = deepcopy(good)
        partial["checks"]["final"]["passed"] = False
        missing = deepcopy(good)
        del missing["checks"]["final"]
        for reply in (dict(checks={"visible":{"passed":False}}), partial, missing, dict(good, run_id="other"),
                      dict(good, deployment="other"), dict(good, failure="timeout"), dict(good, passed=False),
                      dict(failure="no_recommendation")):
            status, payload, stderr = cli_reply("rebuild", reply, str(archive))
            self.assertEqual((status, stderr), (1, ""))
            self.assertIn("failure", payload)

        generate = source_runtime.inputs_for
        for stage, fault in (("visible","seed"), ("selection","seed"), ("final","seed"),
                             ("visible","content"), ("selection","stride")):
            def changed(case, *a, **kw):
                if case.get("name") != stage:
                    return generate(case, *a, **kw)
                if fault == "seed":
                    return generate(dict(case, seed=case["seed"]+123))
                values, hashes = generate(case)
                x = values[0]
                x = x+1 if fault == "content" else x.repeat_interleave(2, -1)[..., ::2]
                return (x, *values[1:]), hashes
            self.launch.reset_mock()
            with self.subTest(stage=stage, fault=fault), patch.object(source_runtime, "inputs_for", changed):
                self.assertEqual(engine.rebuild(archive), dict(failure="input_mismatch", scenario=stage))
                self.launch.assert_not_called()
        case = dict(name="visible", seed=42, args=[dict(scalar=2), *[dict(dtype="float32", device="cuda", shape=[8])]*2])
        (s, x, y), hashes = generate(case)
        source_runtime.verify_materialized(case, (s,x,y), hashes, hashes)
        for wrong in ((s,y,x),(3,x,y)):
            with self.assertRaises(ValueError):
                source_runtime.verify_materialized(case, wrong, hashes, hashes)

    def test_failed_restart_survives_interrupt(self):
        args = self.job(max_candidates=1, rounds=3)
        timer = Mock(side_effect=self.timer)
        save = source_task.save_result

        def interrupt(path, record):
            save(path, record)
            if path.stem in {"visible-ab-compare-2", "restart-visible-0"}:
                raise InterruptedError

        def mismatch(*values):
            check, obj = simulated(*values)
            check["execution"].update(actual=None, calls=2, kernels=None)
            return dict(passed=False, kind="numeric", reason="wrong output", execution=check["execution"]), obj

        with patch.object(source_task, "save_result", interrupt):
            with self.assertRaises(InterruptedError):
                source_task.run_source(*args, measure=timer)
            with patch.object(engine, "prepare", mismatch), self.assertRaises(InterruptedError):
                source_task.run_source(*args, measure=timer)
        self.assertEqual(timer.call_count, 16)
        for _ in range(2):
            source_task.run_source(*args, measure=timer)
            result = load_object(args[0] / "summary.json")
            self.assertFalse(result["recommended"])
            self.assertIsNone(result["selected"])
            self.assertEqual(result["completed_pairs"], 8)
            self.assertEqual(result["remaining_budget"], 10)
            self.assertEqual(result["compiler"]["restarts"], 1)
            self.assertEqual(timer.call_count, 16)
            self.assertEqual(result["attempts"][0]["restart_failure"]["kind"], "numeric")
            self.launch.assert_not_called()
            export_source_zip(args[0])

    def test_restart_scope_and_environment_retry(self):
        for kind in ("toolchain", "alias"):
            args = self.job(max_candidates=2)
            save = source_task.save_result

            def stop(path, record):
                save(path, record)
                if path.stem == "visible-aa-candidate-1":
                    raise InterruptedError

            def fail(*values):
                check, _ = simulated(*values)
                execution = dict(check["execution"], actual=None, kernels=None)
                return dict(passed=False, reason=kind, kind=kind, execution=execution), None

            def timer(fn, *a, **kw):
                if not getattr(fn, "__self__", None) and Path(fn.__code__.co_filename).name == "candidate.py":
                    return [1.5]*5
                return self.timer(fn, *a, **kw)

            with self.subTest(kind=kind):
                with patch.object(source_task, "save_result", stop), self.assertRaises(InterruptedError):
                    source_task.run_source(*args, measure=timer)
                if kind == "toolchain":
                    with patch.object(engine, "prepare", fail), self.assertRaisesRegex(RuntimeError, "environment"):
                        source_task.run_source(*args, measure=timer)
                else:
                    with patch.object(engine, "prepare", fail):
                        source_task.run_source(*args, measure=timer)
                source_task.run_source(*args, measure=timer)
                s = load_object(args[0]/"summary.json")
                self.assertTrue(s["recommended"])
                self.assertEqual(s["selected"], s["attempts"][int(kind=="alias")]["candidate_id"])
                self.assertEqual(s["attempts"][0]["outcome"], "passed" if kind=="toolchain" else "restart_failed")
                export_source_zip(args[0])

    def test_deployment_sequence(self):
        folder = self.service.root
        folder.mkdir(exist_ok=True)
        for name in ("candidate.py", "original.py"):
            (folder / name).write_text("def op(x): return {'out': (x+1, [x, None])}")
        settings = dict(rtol=.001, atol=.0001, scenarios=[
            dict(name="visible", seed=7, args=[dict(dtype="float32", shape=[256])])])

        class Sequence(Simulated):
            cached = [False]

            def fn(self, x):
                out = super().fn(x)
                if self.calls in bad:
                    out["out"][0].add_(1)
                if fault == "reuse":
                    if self.calls == 1:
                        self.buffer = out
                    return self.buffer
                if self.calls == 40 and fault == "mutation":
                    x.add_(1)
                if self.calls == 132 and fault == "recompile":
                    self.graphs += 1
                if self.calls == 56 and fault == "dispatch":
                    self.calls += 1
                return out

        fault = None
        for bad in (range(2, 100), [1], [2], [50], [100], range(5, 100, 5), [137], [37], []):
            with self.subTest(bad=bad), patch.object(engine, "Compiled", Sequence):
                record = deployment.measure(folder/"original.py", folder/"candidate.py", "op", settings)
                # One transient at timed position 37 is outside the sampled positions.
                if bad and bad != [37]:
                    self.assertEqual(record.get("failure"), "semantic")
                    self.assertEqual(record["position"], 37 if bad == [137] else next(i for i in deployment.SAMPLED if i in bad))
                else:
                    self.assertEqual(record["rows"]["visible"]["dispatches"], 100)
                    self.assertEqual(record["rows"]["visible"]["validation"]["calls"], 100)
        for fault, kind in (("reuse","alias"), ("mutation","mutation"), ("recompile","dispatch"), ("dispatch","dispatch")):
            with self.subTest(fault=fault), patch.object(engine, "Compiled", Sequence):
                record = deployment.measure(folder/"original.py", folder/"candidate.py", "op", settings)
                self.assertEqual(record["kind"], kind)

    def test_deployment_veto(self):
        failures = [dict(failure="child_error", exit_code=1), dict(failure="timeout"),
                    dict(failure="invalid_response"), dict(failure="execution", kind="dispatch"),
                    dict(failure="toolchain", kind="OSError")]
        failures.extend(dict(failure="semantic", kind=kind, scenario="visible", stage="compiled_first")
                        for kind in ("numeric", "shape", "dtype", "structure", "mutation"))
        for failure in failures:
            with self.subTest(failure=failure):
                self.launch.reset_mock()
                self.launch.return_value = failure
                args = self.job(max_candidates=1)
                source_task.run_source(*args, measure=self.timer)
                source_task.run_source(*args, measure=Mock(side_effect=AssertionError))
                self.launch.assert_called_once()
                summary = load_object(args[0] / "summary.json")
                self.assertFalse(summary["recommended"])
                self.assertIsNone(summary["selected"])
                self.assertEqual(summary["deployment_failure"], failure)
                for name in ("candidate.py", "patch.diff", "deployment.json"):
                    self.assertFalse((args[0] / name).exists())
                self.assertTrue((args[0] / "trials/01/candidate.py").exists())
                export_source_zip(args[0])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.service = Workbench(tmp.name)
        self.profile = frozen_profiler()
        self.live_profile = source_task.profile_entry
        env = dict(cuda=True, compile_api=True, backends=["inductor"], triton={"simulated":"test"})
        self.launch = Mock(return_value=dict(failure="unavailable", kind="no_cuda", stage="setup"))
        for mock in (patch.object(engine, "launch", self.launch),
                     patch.object(engine, "environment", return_value=env),
                     patch.object(engine, "prepare", side_effect=simulated),
                     patch.object(source_task, "profile_entry", self.profile)):
            mock.start()
            self.addCleanup(mock.stop)

    def job(self, seed=72, *, backend="auto", expected_calls=100000, single=False, rounds=2, **kwargs):
        source, spec, _ = workload("gate")
        if single:
            source = "import torch\n\ndef compute(x):\n    return x.clone()\n"
        settings = json.loads(spec)
        settings.update(samples=5, rounds=rounds)
        settings["scenarios"][1]["seed"] = seed
        settings["final"]["seed"] = seed+1
        uid = uuid4().hex
        with patch("kernalagent.workbench.subprocess.Popen"):
            job = self.service.submit_source(uid, "op.py", source, json.dumps(settings), "compute", "test",
                                             backend=backend, expected_calls=expected_calls, **kwargs)
        folder = self.service.job_dir(uid)
        return self.service.run_dir(uid), job, folder / "source.py", folder / "inputs.json"

    @staticmethod
    def timer(fn, args, config, **kwargs):
        if getattr(fn, "__self__", None):
            fn.__self__.calls += engine.calls_per_arm(config)
            return [1.] * 5
        return [2.] * 5

    def test_resume_each_committed_boundary(self):
        for name in ("profile", "probe", "plan", "choice", "check-visible", "visible-aa-candidate-1",
                     "visible-ab-compare-1", "feedback", "freeze", "check-selection", "screen", "check-final",
                     "before-process", "process", "candidate", "patch", "deployment", "before-summary", "summary"):
            with self.subTest(name=name):
                rounds = 3 if name == "process" else 2
                args = self.job(max_candidates=1, rounds=rounds)
                self.launch.reset_mock()
                timer = Mock(side_effect=self.timer)
                save = source_task.save_result

                def interrupt(path, record):
                    if name == f"before-{path.stem}":
                        raise InterruptedError
                    write = save if path.suffix == ".json" else source_task.freeze_text
                    write(path, record)
                    if path.stem == name:
                        raise InterruptedError

                with patch.object(engine, "probe", wraps=engine.probe) as probe:
                    with (patch.object(source_task, "save_result", interrupt),
                          patch("kernalagent.source_search.freeze_text", interrupt),
                          patch("kernalagent.source_search.save_result", interrupt),
                          self.assertRaises(InterruptedError)):
                        source_task.run_source(*args, measure=timer)
                    if name != "summary":
                        for file in ("candidate.py","patch.diff","deployment.json"):
                            self.assertFalse((args[0] / file).exists())
                    source_task.run_source(*args, measure=timer)
                    probe.assert_called_once()
                result = load_object(args[0] / "summary.json")
                self.assertEqual(self.launch.call_count, 2 if name == "before-process" else 1)
                self.assertEqual(result["selected"], "inductor-original")
                self.assertEqual((result["completed_pairs"], timer.call_count), (6*rounds, 12*rounds))
                if name == "process":
                    self.assertEqual(result["reused_pairs"], 18)
                self.assertEqual(result["compiler"]["plans"], 1)
                self.assertEqual(result["compiler"]["restarts"], int(name in {
                    "check-visible", "visible-aa-candidate-1", "visible-ab-compare-1", "check-selection"}))
                export_source_zip(args[0])

    def test_probe_authorization(self):
        for options, reason in [(dict(compile_budget=0), "budget"), (dict(pair_budget=1), "budget"),
                                (dict(expected_calls=1), "single_invocation"), (dict(single=True), "no_visible_chain")]:
            args = self.job(**options)
            with patch.object(engine, "probe", side_effect=AssertionError("unfunded probe")), \
                    patch.object(source_task, "profile_entry", self.live_profile):
                source_task.run_source(*args, measure=self.timer)
            summary = load_object(args[0] / "summary.json")
            self.assertEqual(summary["compiler"]["plans"], 0)
            self.assertEqual(summary["selection"]["compiler"]["excluded"], reason)
            export_source_zip(args[0])

        args = self.job(expected_calls=1, backend="inductor")
        with patch.object(engine, "probe", wraps=engine.probe) as probe:
            source_task.run_source(*args, measure=self.timer)
            probe.assert_called_once()
        self.assertFalse(load_object(args[0] / "summary.json")["recommended"])

    def test_failed_final(self):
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
            ("process.json", "failure", "changed"), ("trials/01/check-visible.json","execution.calls",8),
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
