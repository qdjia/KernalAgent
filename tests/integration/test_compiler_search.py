import json
import tempfile
import torch
import unittest
from kernelagent.agent import runner
from kernelagent.agent.model_api import ModelReply
from kernelagent.benchmarking.costs import CACHES
from benchmarks.evaluate_feedback import workload
from copy import deepcopy
from pathlib import Path
from tests.support.compiler import Simulated, cli_reply, simulated, synthetic_clock, synthetic_samples
from tests.support.source import frozen_profiler
from unittest.mock import Mock, patch
from uuid import uuid4
from kernelagent.benchmarking.experiment import load_object, save_result
from kernelagent.benchmarking.pair import fingerprint
from kernelagent.runtime import deployment, inductor as engine, inputs as source_runtime, trials as source_task
from kernelagent.evidence.archive import export_source_zip
from kernelagent.workbench.service import Workbench


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for the worker harness")
class CompilerSearchTests(unittest.TestCase):
    def test_restart_history_cannot_override_veto(self):
        args = self.job(max_candidates=1, rounds=3)
        runner.run_source(*args, measure=self.timer)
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
            runner.run_source(*args, measure=Mock(side_effect=AssertionError))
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
        from kernelagent.agent import runner as source_search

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
                    runner.run_source(*args, measure=self.timer)
                for name in ("summary.json","deployment.json","candidate.py","patch.diff"):
                    self.assertFalse((directory / name).exists())
                self.assertTrue((directory / "trials/01/candidate.py").exists())

    def test_rebuild_identity_and_protocol(self):
        args = self.job(max_candidates=1)
        runner.run_source(*args, measure=self.timer)
        archive = args[0].parent / "task.zip"
        archive.write_bytes(export_source_zip(args[0]))
        plan = load_object(args[0] / "plan.json")["result"]
        spec = load_object(args[0] / "deployment.json")
        batch = dict(compiled_ms=1, eager_ms=2, error=0)
        rows = {k:dict(inputs=plan["input_digests"][k], dispatches=100, first=batch, remaining=batch,
                       validation=dict(calls=100, elapsed_ms=5, max_abs_error=0)) for k in spec["scenarios"]}
        self.launch.return_value = dict(runtime=spec["runtime"], environment=spec["environment"], wrapper_ms=5,
            caches=dict.fromkeys(CACHES, "empty"), calls=100, graphs=1, cache_hits=[False],
            sampled=list(deployment.SAMPLED), rows=rows)
        request = dict(settings=load_object(args[0] / "summary.json")["inputs"])
        raw = self.launch.return_value
        deployment.validate_reply("measure", request, raw, plan)
        for key in ("dispatches", "validation", "inputs", "remaining"):
            invalid = deepcopy(raw)
            del invalid["rows"]["visible"][key]
            with self.subTest(key=key), self.assertRaises((ValueError, KeyError)):
                deployment.validate_reply("measure", request, invalid, plan)
        good = deployment.rebuild(archive)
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
            with self.subTest(stage=stage, fault=fault), patch.object(deployment, "inputs_for", changed):
                self.assertEqual(deployment.rebuild(archive), dict(failure="input_mismatch", scenario=stage))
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
                runner.run_source(*args, measure=timer)
            with patch.object(engine, "prepare", mismatch), self.assertRaises(InterruptedError):
                runner.run_source(*args, measure=timer)
        self.assertEqual(timer.call_count, 16)
        for _ in range(2):
            runner.run_source(*args, measure=timer)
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

        from kernelagent.evidence.artifacts import compact
        from kernelagent.evidence.verify import open_source_evidence

        compact(args[0], apply=True)
        with open_source_evidence(args[0]) as (bundle, proof):
            self.assertFalse(proof["recommended"])
            self.assertTrue(list(bundle.glob("trials/*/restart-*.json")))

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
                    return synthetic_samples(1.5, a[1], **kw)
                return self.timer(fn, *a, **kw)

            with self.subTest(kind=kind):
                with patch.object(source_task, "save_result", stop), self.assertRaises(InterruptedError):
                    runner.run_source(*args, measure=timer)
                if kind == "toolchain":
                    with patch.object(engine, "prepare", fail), self.assertRaisesRegex(RuntimeError, "environment"):
                        runner.run_source(*args, measure=timer)
                else:
                    with patch.object(engine, "prepare", fail):
                        runner.run_source(*args, measure=timer)
                runner.run_source(*args, measure=timer)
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
                runner.run_source(*args, measure=self.timer)
                runner.run_source(*args, measure=Mock(side_effect=AssertionError))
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
        self.enterContext(synthetic_clock())
        for mock in (patch.object(deployment, "launch", self.launch),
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
        with patch("kernelagent.workbench.service.subprocess.Popen"):
            job = self.service.submit_source(uid, "op.py", source, json.dumps(settings), "compute", "test",
                                             backend=backend, expected_calls=expected_calls, **kwargs)
        folder = self.service.job_dir(uid)
        return self.service.run_dir(uid), job, folder / "source.py", folder / "inputs.json"

    @staticmethod
    def timer(fn, args, config, **kwargs):
        if getattr(fn, "__self__", None):
            fn.__self__.calls += engine.calls_per_arm(config)
            return synthetic_samples(1., config, **kwargs)
        return synthetic_samples(2., config, **kwargs)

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
                          patch("kernelagent.agent.runner.freeze_text", interrupt),
                          patch("kernelagent.agent.runner.save_result", interrupt),
                          self.assertRaises(InterruptedError)):
                        runner.run_source(*args, measure=timer)
                    if name != "summary":
                        for file in ("candidate.py","patch.diff","deployment.json"):
                            self.assertFalse((args[0] / file).exists())
                    runner.run_source(*args, measure=timer)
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
                runner.run_source(*args, measure=self.timer)
            summary = load_object(args[0] / "summary.json")
            self.assertEqual(summary["compiler"]["plans"], 0)
            self.assertEqual(summary["selection"]["compiler"]["excluded"], reason)
            export_source_zip(args[0])

        args = self.job(expected_calls=1, backend="inductor")
        with patch.object(engine, "probe", wraps=engine.probe) as probe:
            runner.run_source(*args, measure=self.timer)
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
            runner.run_source(*args, measure=self.timer)
        summary = load_object(args[0] / "summary.json")
        self.assertEqual(summary["final_validation"]["status"], "failed")
        self.assertFalse(summary["recommended"])
        self.assertNotIn("deployment", summary)
        export_source_zip(args[0])

    @patch.dict("os.environ", KERNELAGENT_PLANNER_MODEL="scripted")
    def test_agent_commits_only_affordable_actions(self):
        def choose_other(role, settings, prompt, payload):
            keys = iter(payload["actions"])
            next(keys)
            key = next(k for k in keys if k.startswith("inductor-"))
            row = payload["actions"][key]
            return ModelReply(json.dumps(dict(action=key, hypothesis=row["hypotheses"][0],
                                              fact_ids=row["ops"][:1], assessment="untested")), {})

        backend = Mock(source="scripted")
        backend.complete.side_effect = choose_other
        with patch("kernelagent.agent.decision.ChatBackend", return_value=backend):
            for budget in (0, 12):
                args = self.job(agent="planner", pair_budget=budget, max_candidates=1)
                runner.run_source(*args, measure=self.timer)
                runner.run_source(*args, measure=Mock(side_effect=AssertionError))
                summary = load_object(args[0] / "summary.json")
                export_source_zip(args[0])
                if not budget:
                    backend.complete.assert_not_called()
                    self.assertEqual(summary["agent_skips"], [dict(turn=1, reason="pair_budget")])
                    self.assertEqual(summary["costs"]["models"]["model_calls"], 0)
        backend.complete.assert_called_once()
        step, = summary["agent_decisions"]
        self.assertEqual(step["audit"]["status"], "validated", step)
        self.assertNotEqual(step["default"], step["selected"])
        trial, = summary["attempts"]
        self.assertEqual(trial["candidate_id"], step["audit"]["output"]["action"])
        self.assertEqual(set(trial["measurements"]), {"visible", "selection"})
        self.assertEqual(summary["completed_pairs"], budget)
        path = args[0] / "check-agent-1.json"
        record = load_object(path)
        record["result"]["audit"]["output"]["action"] = "stop"
        record["sha256"] = fingerprint(record["result"])
        save_result(path, record)
        with self.assertRaises(ValueError):
            export_source_zip(args[0])

    @patch.dict("os.environ", KERNELAGENT_PLANNER_MODEL="scripted")
    def test_visible_stop_seals_before_screening(self):
        def stop(role, settings, prompt, payload):
            return ModelReply(json.dumps(dict(action="stop", hypothesis="insufficient_evidence",
                                              fact_ids=[next(iter(payload["facts"]))], assessment="untested")), {})

        requests = []
        for seed, schedule in ((72, None), (457, "single")):
            args = self.job(seed, agent="feedback", kernel_search=schedule)
            backend = Mock(source="scripted")
            backend.complete.side_effect = stop
            with patch("kernelagent.agent.decision.ChatBackend", return_value=backend):
                for _ in range(2):
                    runner.run_source(*args, measure=Mock(side_effect=AssertionError))
            backend.complete.assert_called_once()
            summary = load_object(args[0] / "summary.json")
            self.assertEqual((summary["stop"], summary["completed_pairs"]), ("agent_stop", 0))
            self.assertEqual(summary["final_validation"]["status"], "skipped_no_winner")
            self.assertEqual(summary["costs"]["models"]["action_changes"], 1)
            export_source_zip(args[0])
            requests.append((args[1]["compiler"], args[1]["budget"], backend.complete.call_args.args[-1]))
        self.assertEqual(*requests)

    def test_hidden_scope_and_model_reservation(self):
        snapshots = []
        for seed in [72, 457]:
            args = self.job(seed, model_proposal=True)
            requests = []

            class Backend:
                source = "scripted"

                def complete(self, role, settings, prompt, payload):
                    requests.append(payload)
                    return ModelReply("{}", {})

            with patch("kernelagent.agent.decision.ChatBackend", Backend):
                runner.run_source(*args, measure=self.timer)
            result = load_object(args[0] / "summary.json")
            self.assertEqual(len(requests), 1)
            self.assertEqual(result["compiler"]["plans"], 1)
            snapshots.append((requests, result["freeze"]["shortlist"], result["freeze"]["stop"],
                              [r["candidate_id"] for r in result["feedback"]]))
        self.assertEqual(*snapshots)

    def test_resealed_evidence(self):
        args = self.job(max_candidates=1)
        runner.run_source(*args, measure=self.timer)
        directory = args[0]
        for relative, keys, value in [
            ("summary.json","reused_pairs",1), ("summary.json","reused_turns",[1]),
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
                    runner.run_source(*args, measure=Mock(side_effect=AssertionError))
                path.write_bytes(raw)
