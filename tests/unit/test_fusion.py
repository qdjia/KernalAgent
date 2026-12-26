"""The lowering and the evidence contract need no compiler or device."""
import json
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from benchmarks import agent_metrics, device_control, evaluate_triton as study, row_protocol
from kernelagent.agent import hypotheses
from kernelagent.agent.decision import CallJournal
from kernelagent.agent.model_api import ModelReply, model_settings
from kernelagent.agent.search import next_turn, search_budget
from kernelagent.agent.feedback import schedule_revision
from kernelagent.benchmarking.costs import research_break_even
from kernelagent.benchmarking.pair import fingerprint
from kernelagent.evidence.verify import verify_cost_scope
from kernelagent.optimization.reduction import verify_specializations
from kernelagent.optimization.fusion import SCHEDULED, configured, emit, fusion_candidate, lower, revise
from kernelagent.runtime import inductor as engine
from kernelagent.runtime.trials import calibrate_timing, verify_pair_record


class PlanningTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        source = patch("kernelagent.agent.model_api.ChatBackend.source", "scripted")
        source.start()
        self.addCleanup(source.stop)
        self.settings = model_settings("planner", planner_model="offline", base_url="http://localhost")
        self.plan = dict(run_id="test", agent=dict(model="offline"), compiler=dict(expected_calls=10))
        self.plan["input_digests"] = {"selection": "private1", "final": "private2"}
        op = dict(id="visible/op-1", line=2, operator="aten.sin", cuda_us=8)
        self.options = [dict(id="a", strategy="reuse", top_hotspots=[op])]
        self.profile = dict(repeats=1, rows=[dict(kernel_count=2)])
        self.answer = dict(action="stop", fact_ids=[op["id"]], hypothesis="unlikely_to_amortize", assessment="untested")

    def decide(self, turn=1, history=(), previous=()):
        payload = hypotheses.request("source", "goal", self.profile, self.options, 12, self.plan, history, previous)
        self.assertNotIn("private", json.dumps(payload))
        return hypotheses.decide(self.root, lambda path, key, fn, closed: (fn(), False), False,
                                 self.plan, self.settings, CallJournal(self.root/"journal", "test"),
                                 None, payload, turn)

    def test_committed_and_unconfirmed_requests(self):
        followup = self.answer | dict(assessment="inconclusive", fact_ids=["result"])
        with patch("kernelagent.agent.decision.bounded_complete", side_effect=[
                InterruptedError, ModelReply(json.dumps(followup), {"prompt_tokens": 45})]) as api:
            with self.assertRaises(InterruptedError):
                self.decide()
            result = self.decide()
            self.assertEqual(result["audit"]["reason"], "interrupted_call")
            self.assertFalse(result["audit"]["returned"])
            self.assertEqual(api.call_count, 1)
            fact = dict(candidate_id="a", outcome="within_noise", check=dict(passed=True, detail="private3"),
                        timing=dict(speedup=1.01, secret="private4"))
            decision = self.decide(2, [fact], [result])
            self.assertEqual(decision["selected"], "stop")
            self.assertNotIn("raw_reply", decision["audit"])
            self.assertEqual(self.decide(2, [fact], [result]), decision)
            fact["timing"]["speedup"] = 100
            with self.assertRaisesRegex(ValueError, "committed facts"):
                self.decide(2, [fact], [result])
            self.assertEqual(api.call_count, 2)

    def test_fallback_has_no_authority_to_invent_actions_or_facts(self):
        root = self.root
        for change, reason in ((dict(action="unauthorized"), "invalid_output"),
                               (dict(fact_ids=["selection/op-1"]), "invalid_facts"),
                               (dict(assessment="supported"), "invalid_facts"),
                               (dict(hypothesis="bandwidth saturated"), "invalid_output"),
                               ({}, "timeout")):
            with self.subTest(change=change), patch("kernelagent.agent.model_api.ChatBackend.complete",
                    return_value=ModelReply(json.dumps(self.answer | change), {}),
                    side_effect=None if change else TimeoutError):
                self.root = root / next(iter(change), "timeout")
                self.root.mkdir()
                decision = self.decide()
                self.assertEqual(decision["selected"], "a")
                self.assertEqual(decision["audit"]["reason"], reason)
                self.assertEqual(decision["audit"]["returned"], bool(change))

    def test_visible_latency_and_launch_claims_are_distinct(self):
        item = self.options[0] | dict(strategy="change_block", program=dict(config=dict(block=128)), elements=4099)
        plan = self.plan | dict(contract=15, sm_count=24, limits=dict(max_candidates=2))
        check = dict(passed=True, execution=dict(actual="triton", block=256, kernels=1))
        prior = dict(candidate_id="parent", outcome="not_amortized", elements=4099, check=check,
                     timing=dict(quality="stable", verdict="候选更快", issues=[], private="secret"))
        payload = hypotheses.request("source", "goal", self.profile, [item], 27, plan, [prior], [])
        self.assertNotIn("secret", json.dumps(payload))
        self.assertEqual(payload["facts"]["result"]["grid"], 17)
        self.assertEqual(payload["actions"]["a"]["grid"], 33)
        answer = dict(action="a", hypothesis="increase_grid_parallelism", assessment="supported",
                      fact_ids=["visible/op-1", "result"])
        self.assertEqual(hypotheses.validate(answer, payload), answer)
        for change in [dict(action="parent"), dict(action="block512"), dict(assessment="refuted"),
                       dict(fact_ids=["final/op-1", "result"])]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                hypotheses.validate(answer | change, payload)
        prior["timing"]["verdict"] = "当前数据不足以确认收益"
        payload = hypotheses.request("source", "goal", self.profile, [item], 27, plan, [prior], [])
        with self.assertRaises(ValueError):
            hypotheses.validate(answer, payload)

    def test_partial_checks_and_unexecuted_choices_get_no_credit(self):
        counts = Counter()
        row = dict(quality=dict(status="stable", issues=[]), speedup=2, baseline_ms=2, candidate_ms=1, threshold_ms=0)
        trial = dict(candidate_id="a", correctness=dict(visible=dict(passed=True)),
                     measurements=dict(visible=row), outcome="passed")
        record = agent_metrics.trial_record(trial, counts, Counter())
        self.assertFalse(record["stable"] or record["correct"])
        audit = dict(turn=1, status="validated", attempted=True, returned=True, elapsed_ms=1, usage={})
        agent_metrics.action_record(dict(attempts=[trial], choices=[dict(candidate_id="a")]),
                                    dict(audit=audit, selected="b", default="a"), counts, Counter())
        self.assertEqual((counts["validated"], counts["adopted"], counts["executed"]), (1, 0, 0))


class LoweringTests(unittest.TestCase):
    def setUp(self):
        self.source = "def op(left, right):\n    z = right - left\n    return z * 3.5"
        keys = ("i0", "i1", "n1.0", "n2.0")
        values = {key: dict(shape=[7], dtype="torch.float32", storage=key, device="cuda:0", contiguous=True)
                  for key in keys}
        self.graph = dict(inputs=[{"ref": "i0"}, {"ref": "i1"}], values=values, returns={"ref": "n2.0"},
                          nodes=[dict(id="n1", operator="aten.sub.Tensor", random=False, outputs=["n1.0"],
                                      arguments=[[{"ref": "i1"}, {"ref": "i0"}], {"dict": []}]),
                                 dict(id="n2", operator="aten.mul.Tensor", random=False, outputs=["n2.0"],
                                      arguments=[[{"ref": "n1.0"}, 3.5], {"dict": []}])])

    def test_operand_order_scalar_and_specialization(self):
        plan = lower(self.source, "op", self.graph)
        self.assertEqual(plan["steps"], [["sub", ["v1", "v0"], "float32"], ["mul", ["v2", 3.5], "float32"]])
        for meta in self.graph["values"].values():
            meta["shape"] = [19, 801]
        self.assertEqual(emit(plan), emit(lower(self.source, "op", self.graph)))
        self.graph["nodes"][1]["arguments"][0][1] = -3.5
        self.assertNotEqual(fingerprint(plan), fingerprint(lower(self.source.replace("3.5", "-3.5"), "op", self.graph)))

    def test_unproved_semantics_rejected(self):
        first, last = self.graph["nodes"]
        for node, change in [(first, dict(random=True)), (first, dict(operator="user.sub.Tensor")),
                             (first, dict(operator="aten.sub_.Tensor")),
                             (last, dict(arguments=[[{"ref": "n2.0"}, 3.5], {"dict": []}])),
                             (last, dict(arguments=[[{"ref": "n1.0"}, 1], {"dict": [["alpha", 2]]}]))]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                lower(self.source, "op", dict(self.graph, nodes=[n | change if n is node else n for n in (first, last)]))
        for expr in ("left.add_(right)", "torch.rand_like(left)", "left if left.ndim else right", "left[:, 1:]"):
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                lower(self.source.replace("right - left", expr), "op", self.graph)

    def test_block_is_part_of_executable_identity(self):
        program = lower(self.source, "op", self.graph, config=SCHEDULED)
        base = configured({}, program)
        variants = [base, revise(base, 128), revise(base, 512)]
        for field in ("id", "source_sha256"):
            self.assertEqual(len({item[field] for item in variants}), 3)
        for item in variants:
            block = item["program"]["config"]["block"]
            code = emit(item["program"])
            self.assertIn(engine.symbol(item["id"]), code)
            self.assertIn(f"triton.cdiv(n, {block})", code)
            self.assertIn(f"out, n, {block}, enable_fp_fusion=False", code)
            self.assertEqual(item["program"]["steps"], program["steps"])
        for block in (256, 256.0, 0, 384, 1024):
            with self.subTest(block=block), self.assertRaises(ValueError):
                revise(base, block)

    def test_last_axis_contract_and_public_schedule(self):
        source = "def op(x, r): return x.mean(-1, True) + x"
        graph = self.graph
        for k, v in graph["values"].items():
            v["shape"] = [3, 1 if k in ("n1.0", "i1") else 513]
            v["stride"] = [v["shape"][1], 1]
        reduce, add = graph["nodes"]
        reduce.update(operator="aten.mean.dim", arguments=[[{"ref":"i0"}, {"list":[-1]}, True], {"dict":[]}])
        add.update(operator="aten.add.Tensor", arguments=[[{"ref":"n1.0"}, {"ref":"i0"}], {"dict":[]}])
        policy = engine.policy("triton", 100000, 2, version=11, kernel_search="feedback")
        plan = dict(entry="op", compiler=policy, limits=dict(pairs_per_candidate=18, max_candidates=2),
                    contract=16, sm_count=24, input_digests={"final": "private"})
        profile = dict(graph=graph, rows=[], repeats=1)
        item = fusion_candidate(source, plan, [profile], dict(top_hotspots=[]))
        self.assertEqual(item["strategy"], "row_fusion")
        payload = hypotheses.request(source, "goal", profile, [item], 36, plan, [], [])
        self.assertNotIn("private", json.dumps(payload))
        action = payload["actions"][item["id"]]
        self.assertEqual((action["grid"], action["width"], action["block"]), (3, 513, 1024))
        self.assertIsNone(hypotheses.call_reason([item], [], plan))
        revision = schedule_revision(item, dict(id="obs", outcome="passed"), policy, plan["limits"], [], 27)
        self.assertEqual((revision["grid"], revision["next_block"]), (3, None))
        with self.assertRaises(ValueError):
            revise(item, 128)
        with self.assertRaises(ValueError):
            fusion_candidate(source, dict(plan, compiler=dict(policy, version=10)), [profile], {})
        settings = dict(scenarios=[dict(name="visible", args=[dict(shape=[3, n], dtype="float32") for n in (513, 1)])],
                        final=dict(name="final", args=[dict(shape=[5, n], dtype="float32") for n in (128, 1)]))
        checks = dict(visible=dict(execution=dict(binary="a", block=1024)),
                      final=dict(execution=dict(binary="b", block=128)))
        verify_specializations(item["program"], settings, checks)
        checks["final"]["execution"]["binary"] = "a"
        with self.assertRaisesRegex(ValueError, "constexpr"):
            verify_specializations(item["program"], settings, checks)
        settings["final"]["args"][1]["shape"] = [128]
        with self.assertRaisesRegex(ValueError, "input roles"):
            verify_specializations(item["program"], settings, checks)
        for axis, keep in (([0], True), ([0, 1], True), ([-1], False)):
            with self.subTest(axis=axis, keep=keep), self.assertRaises(ValueError):
                reduce["arguments"][0][1:] = [{"list":axis}, keep]
                fusion_candidate(source, plan, [profile], {})
        reduce["arguments"][0][1:] = [{"list":[1]}, True]
        for change in (dict(shape=[3, 4097]), dict(shape=[3, 512]), dict(contiguous=False),
                       dict(storage="i1"), dict(dtype="torch.bfloat16")):
            bad = deepcopy(graph)
            bad["values"]["i0"].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                fusion_candidate(source, plan, [dict(graph=bad)], {})

    def test_reduction_cast_version_is_replayable(self):
        source = "import torch\ndef op(x, y): return (x-y).sum(-1, True, dtype=torch.float16)"
        for key, meta in self.graph["values"].items():
            meta["shape"] = [3, 1 if key == "n2.0" else 17]
        self.graph["values"]["n2.0"]["dtype"] = "torch.float16"
        sub, total = self.graph["nodes"]
        sub["arguments"][0].reverse()
        total.update(operator="aten.sum.dim_IntList",
                     arguments=[[{"ref": "n1.0"}, {"list": [-1]}, True], {"dict": [["dtype", "torch.float16"]]}])
        for version in (11, 12, 13):
            plan = dict(entry="op", compiler=dict(version=version))
            program = fusion_candidate(source, plan, [dict(graph=self.graph)], {})["program"]
            code = emit(program)
            self.assertEqual("tl.where(mask, v2.to(tl.float16)" in code, version >= 12)
            if version == 13:
                self.assertEqual(program["reductions"], [dict(output=3, operand=2, op="sum", cast="float16", identity="zero")])
            self.assertEqual(program.get("reduction_dtype"), "float16" if version == 12 else None)

    def test_feedback_changes_action_with_identical_plan(self):
        parent = dict(id="first", program=dict(config=SCHEDULED), elements=32001)
        policy = engine.policy("triton", 10000, 2, version=7, kernel_search="feedback")
        limits = dict(max_candidates=2, pairs_per_candidate=18)
        attempts = [dict(economics={}, measurements=dict(visible=dict(pairs=[dict(gpu_wall_ms=25)])))]
        timing = dict(speedup=1.1, candidate_ms=.2, baseline_ms=.22, threshold_ms=.01)
        fact = dict(id="visible-id", check=dict(execution=dict(elapsed_ms=40)), timing=timing)
        for outcome, delta, expected in (
            ("passed", {}, 128), ("passed", dict(candidate_ms=.05, speedup=4.4), None),
            ("within_noise", dict(threshold_ms=.25), None), ("within_noise", dict(threshold_ms=.03), 128),
            ("regression", dict(candidate_ms=.5, speedup=.44), 128),
            ("measurement_unstable", {}, None), ("correctness_failed", {}, None),
            ("restart_failed", {}, None), ("not_amortized", dict(candidate_ms=.005), None),
        ):
            with self.subTest(outcome=outcome, delta=delta):
                measured = dict(fact, outcome=outcome, timing=timing | delta)
                choice = schedule_revision(parent, measured, policy, limits, attempts, 27)
                self.assertEqual(choice["next_block"], expected)
                self.assertEqual(choice["evidence"], "visible-id")
        measured = dict(fact, outcome="passed")
        for size, calls, reason in ((4099, 10000, "explore_underfilled_grid"),
                                    (4099, None, "unknown_horizon"), (4099, 10, "insufficient_horizon"),
                                    (127, 10000, "no_grid_shortfall"), (32001, 10000, "no_grid_shortfall")):
            choice = schedule_revision(dict(parent, elements=size), measured, dict(policy, version=8, expected_calls=calls),
                                       limits, attempts, 27, sm_count=24)
            self.assertEqual(choice["reason"], reason)
            self.assertEqual(choice["next_block"], 128 if reason == "explore_underfilled_grid" else None)
        for budget, cap, limit, reason in [(26,2,2,"pair_budget"), (27,1,2,"candidate_limit"), (27,2,1,"compile_budget")]:
            decision = schedule_revision(parent, measured, dict(policy, limit=limit),
                                         dict(limits, max_candidates=cap), attempts, budget)
            self.assertEqual(decision["reason"], reason)
        for size, strategy, expected in [(32001,"fixed",512), (100000,"feedback",512), (129,"feedback",None),
                                         (32001,"single",None)]:
            choice = schedule_revision(dict(parent, elements=size), measured, dict(policy, kernel_search=strategy),
                                       limits, attempts, 27)
            self.assertEqual(choice["next_block"], expected)

    def test_search_wall_adds_once_only_to_deployment(self):
        fresh = dict(estimate=dict(extra_ms=10, break_even_calls=10),
                     observed=dict(rows=dict(visible=dict(remaining=dict(eager_ms=198, compiled_ms=99)))))
        row = dict(search_wall_ms=120, deployment=dict(fresh_process=fresh))
        self.assertEqual(research_break_even(row), 130)
        self.assertIsNone(research_break_even(dict(row, search_wall_ms=None)))
        fresh["scope"] = "initialized_only"
        self.assertIsNone(research_break_even(dict(row, contract=13)))
        fresh["scope"] = "same_cache_estimate"
        self.assertEqual(research_break_even(dict(row, contract=13)), 130)
        fresh["estimate"]["break_even_calls"] = None
        self.assertIsNone(research_break_even(row))

    def test_search_caps(self):
        settings = dict(rounds=3, scenarios=[{}, {}])
        for mode, pairs, plans, expected in (
            ("single", None, None, (36, 1, False)), ("feedback", None, None, (45, 2, False)),
            ("fixed", None, None, (45, 2, False)), ("feedback", 29, None, (29, 2, True)),
            ("feedback", 0, 1, (0, 1, True)), ("feedback", None, 1, (36, 1, True)),
        ):
            limits, cap, warning = search_budget(settings, 2, pairs, plans, mode)
            self.assertEqual((limits["pair_budget"], cap, bool(warning)), expected)

    def test_visible_baseline_pilot_replays_ordered_prefix(self):
        original, visible = object(), object()
        settings = dict(block_size=16, samples=25, warmup=3)
        for selected, blocks in ((16, [16]), (64, [16, 64]), (None, [16, 64])):
            calls = []

            def measure(fn, args, timing):
                self.assertIs(fn, original)
                self.assertIs(args, visible)
                block = timing["block_size"]
                calls.append(block)
                return [1.0 if block == selected or len(calls) % 2 else 3.0] * timing["samples"]

            with self.subTest(selected=selected), TemporaryDirectory() as tmp:
                root = Path(tmp)
                pilot = calibrate_timing(root, settings, "plan", original, visible, measure=measure)
                self.assertEqual(pilot["selected"], selected)
                self.assertEqual(calls, [block for block in blocks for _ in range(4)])
                self.assertEqual(pilot, calibrate_timing(root, settings, "plan"))
                with self.assertRaises(ValueError):
                    calibrate_timing(root, dict(settings, warmup=4), "plan")

    def test_serial_time_bounds_and_restart(self):
        pair = dict(gpu_wall_ms=10, binding=dict(scenario="visible"), evidence="pair")
        trial = dict(measurements=dict(visible=dict(pairs=[pair])), correctness={})
        record = dict(search_wall_ms=12, elapsed_current_process_ms=13, completed_pairs=1, reused_pairs=0,
                      attempts=[trial], costs=dict(gpu_wall_ms=10), final_validation={},
                      selection=dict(analysis_ms=0), compiler=dict(generation_ms=2), process_scope="continuous",
                      reused_sha256=fingerprint([]))
        plan = dict(contract=13, probe={})
        verify_cost_scope(record, plan, {})
        for field, bad in (("search_wall_ms", .001), ("search_wall_ms", 11), ("elapsed_current_process_ms", 11),
                           ("reused_pairs", 40000), ("reused_pairs", False), ("completed_pairs", True)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify_cost_scope(record | {field: bad}, plan, {})
        resumed = dict(record, elapsed_current_process_ms=1, reused_pairs=1, reused_sha256=fingerprint(["pair"]))
        verify_cost_scope(dict(resumed, process_scope="after_winner"), plan, {})
        verify_cost_scope(dict(resumed, process_scope="resumed", search_wall_ms=None), plan, {})
        later = dict(resumed, process_scope="resumed", search_wall_ms=None, completed_pairs=2,
                     attempts=[trial, trial], elapsed_current_process_ms=10.002, final_validation=dict(check={}, elapsed_ms=2))
        with self.assertRaisesRegex(ValueError, "process time"):
            verify_cost_scope(later, plan, {})
        verify_cost_scope(dict(later, elapsed_current_process_ms=12), plan, {})
        with TemporaryDirectory() as tmp:
            checks = dict(visible=dict(execution=dict(elapsed_ms=3)))
            first = dict(trial, folder="trials/01", correctness=checks)
            second = dict(trial, folder="trials/02", correctness=checks,
                          measurements=dict(visible=dict(pairs=[dict(pair, evidence="next")])))
            prior = ["probe.json", "selection.json", "trials/01/check-visible.json"]
            run = dict(later, attempts=[first, second], selection=dict(analysis_ms=1, compiler=dict(generation_ms=1)),
                       reused_stages=prior, elapsed_current_process_ms=15)
            verify_cost_scope(run, dict(plan, contract=14), {}, Path(tmp))
            for change in (dict(elapsed_current_process_ms=12), dict(reused_stages=prior[1:])):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    verify_cost_scope(run | change, dict(plan, contract=14), {}, Path(tmp))

    def test_explicit_unavailable_never_runs_another_backend(self):
        config = engine.policy("triton", 1000, 1, version=5)
        plan = dict(compiler=config, environment=dict(cuda=True, triton={}))
        plan["probe"] = engine.probe_plan(plan)
        result = engine.expand(dict(eligible=[dict(id="rewrite")], analysis={}), plan, [])
        self.assertEqual(result["eligible"], [])
        self.assertEqual(result["reason"], "triton_missing")

    def test_auto_uses_independent_availability(self):
        catalog = dict(eligible=[dict(id="rewrite", origin="local_generation")], analysis={
            "visible": dict(complete=True, opportunities=[], repeats=1, coverage=dict(kernel=dict(count=2)))})
        profile = [dict(name="visible", graph=self.graph, rows=[dict(cuda_us=1, id="op", line=2, operator="sub")])]
        for mode, ind, triton, complete, expected in [
            ("auto", False, True, True, ["triton", "eager"]),
            ("auto", True, True, False, ["original", "eager", "rewrite"]),
            ("auto", True, True, True, ["triton", "eager", "original", "rewrite"]),
            ("auto", False, False, True, ["eager"]),
            ("triton", False, True, True, ["triton"]),
            ("inductor", False, True, True, []),
        ]:
            with self.subTest(mode=mode, expected=expected):
                catalog["analysis"]["visible"]["complete"] = complete
                env = dict(cuda=True, triton=triton, compile_api=True, backends=["inductor"] if ind else [])
                plan = dict(entry="op", compiler=engine.policy(mode, 100, 2, version=6),
                            environment=env, source_sha256="base")
                with patch.object(engine, "probe", return_value=dict(passed=True) if ind else None,
                                  side_effect=None if ind else engine.probe) as probe:
                    plan["probe"] = engine.probe_plan(plan)
                    self.assertEqual(probe.call_count, int(mode != "triton"))
                result = engine.expand(deepcopy(catalog), plan, profile, self.source)
                if mode == "auto":
                    self.assertEqual(plan["probe"]["triton"]["passed"], triton)
                    self.assertEqual(plan["probe"]["inductor"]["passed"], ind)
                self.assertEqual([c.get("implementation", "eager") for c in result["eligible"]], expected)

    def test_failure_scope_and_budget(self):
        options = [dict(id="triton-x", implementation="triton", source_sha256="a"),
                   dict(id="inductor-original", implementation="original", source_sha256="b"),
                   dict(id="inductor-rewrite", implementation="rewrite", source_sha256="a")]
        catalog = dict(compiler=dict(backends={}, limit=2), eligible=options)
        limits = dict(max_candidates=3, pair_budget=18, pairs_per_candidate=9)
        for kind, limit, expected in [("compile", 2, 2), ("unconfirmed", 2, 2), ("numeric", 2, 1),
                                      ("dll_load", 2, 2), ("compile", 1, 0), ("no_cuda", 2, 0)]:
            catalog["compiler"]["limit"] = limit
            trial = dict(candidate_id="triton-x", candidate_sha256="a", economics={}, measurements={},
                         correctness=dict(visible=dict(kind=kind)), outcome="correctness_failed")
            with self.subTest(kind=kind, limit=limit):
                legal, _, _, stop = next_turn(catalog, [trial], limits, False)
                self.assertEqual(legal, options[1:1+expected])
                self.assertEqual(bool(stop), not expected)
        trial.update(outcome="measurement_unstable", correctness=dict(visible=dict(passed=True)))
        self.assertEqual(next_turn(catalog, [trial], limits, False)[3], "measurement_unstable")


class DirectEvidenceTests(unittest.TestCase):
    def fixture(self, run="test", inductor=True):
        task = dict(study.suite())["gate"]
        plan = dict(run_id=run, source_sha256="source", compiler=dict(config={}),
                    environment=dict(cuda=True, triton=True, compile_api=True, backends=["inductor"] if inductor else []),
                    input_digests=dict(visible=["x", "y"]))
        summary = dict(inputs=task["settings"], attempts=[dict(candidate_id="triton-abc", candidate_sha256="candidate")])
        spec = study.control_spec(plan, summary)
        checks, pairs = {}, {}
        artifacts = dict(eager="source", triton="ab"*32, inductor="cd"*32)
        summary["attempts"][0]["correctness"] = dict(visible=dict(passed=True, execution=dict(binary=artifacts["triton"])))
        for backend in ("triton", "inductor"):
            if backend == "inductor" and not inductor:
                checks[backend] = dict(unavailable="backend_missing")
                continue
            jit = backend == "triton"
            info = dict(identity=fingerprint([spec, backend]), actual=backend, calls=6, graphs=1, kernels=1,
                        cache_hits=[] if jit else [True], wrapper_ms=1, first_ms=1, elapsed_ms=3)
            if jit:
                info.update(binary=artifacts[backend], activity=[spec["symbol"]], cache="disk", jit_ms=1)
            else:
                info.update(code_sha256=artifacts[backend])
            checks[backend] = dict(passed=True, execution=info, max_abs_error=0, cross_call_error=0,
                                   rtol=.001, atol=.0001, witnesses=[dict(index=i, changed=True, error=0) for i in range(2)])
        for left, right in study.CONTRASTS:
            if not inductor and "inductor" in (left, right):
                continue
            binding = study.binding_for(spec, checks, left, right)
            label = binding["candidate_id"]
            pairs[label] = []
            for i, (key, phase, order) in enumerate(study.pair_schedule("visible", 3)):
                arms, samples = [], []
                for j, role in enumerate(order):
                    backend = left if role == "baseline" else right
                    samples.append([float(len(pairs)+j)]*21)
                    arms.append(study.arm_record(binding, 2*i+j, backend, artifacts[backend],
                                                 int(backend != "eager"), 360, samples[-1]))
                pairs[label].append(dict(binding=binding, id=f"{label}/{key}", phase=phase, order=order, arms=arms,
                                         gpu_wall_ms=100, samples_ms=samples, medians_ms=[r[0] for r in samples]))
        return dict(spec=spec, checks=checks, pairs=pairs), plan, summary

    def test_clock_and_mode_binding(self):
        spec = dict(timing=dict(block_size=4))
        binding = device_control.binding(spec, {}, "graph", "eager", "triton")
        samples = [[.001, .003], [.001, .003]]
        pair = dict(binding=binding, id="pair", phase="ab", order=["baseline", "candidate"],
                    gpu_wall_ms=.07, samples_ms=samples, medians_ms=[.002, .002],
                    host_ms=[[[.001, .002], [.002, .004]]]*2)

        def verify(value):
            verify_pair_record(value, "pair", "ab", pair["order"], binding, 2)

        verify(pair)
        summary = device_control.intervals([pair], "candidate")
        self.assertAlmostEqual(summary["correlation"], 1.)
        self.assertEqual(summary["cuda_ms"]["p90"], .003)
        for changes in (dict(gpu_wall_ms=-1), dict(gpu_wall_ms=float("inf")), dict(gpu_wall_ms=.01),
                        dict(host_ms=[[[2, 1]]*2]*2), dict(host_ms=[[[.001, .005]]*2]*2),
                        dict(binding=device_control.binding(spec, {}, "graph_copy", "eager", "triton"))):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                verify(dict(pair, **changes))
        del pair["host_ms"]
        with self.assertRaises(ValueError):
            verify(pair)

    def test_unbound_or_reordered_crossover(self):
        rows = [dict(label=label, choice=choice, context="fake") for i, label in enumerate(row_protocol.LOADS)
                for choice in row_protocol.sequence(i)]
        with self.assertRaisesRegex(ValueError, "unbound"):
            row_protocol.select(rows)
        for changed in (rows[:-1], rows[::-1], rows + rows[:1]):
            with self.assertRaisesRegex(ValueError, "reordered"):
                row_protocol.select(changed, checks={})

    def test_complete_and_partial_controls(self):
        self.assertEqual(len(study.verify_direct(*self.fixture())), 3)
        self.assertEqual(list(study.verify_direct(*self.fixture(inductor=False))), ["eager-triton"])

    def test_control_substitution(self):
        direct, plan, summary = self.fixture()
        other = self.fixture("another")[0]
        label = "inductor-triton"
        for change in ("all", "one", "swap", "raw", "foreign", "left", "right", "inputs", "timing", "binary"):
            row = deepcopy(direct)
            pairs = row["pairs"]
            p = pairs[label][6]
            if change == "all":
                row = None
            elif change == "one":
                del pairs[label]
            elif change == "swap":
                pairs[label] = pairs["eager-triton"]
            elif change == "raw":
                for k in ("samples_ms", "medians_ms"):
                    p[k] = pairs["eager-triton"][6][k]
            elif change == "foreign":
                pairs[label] = other["pairs"][label]
            elif change == "left":
                p["arms"][0]["dispatches"] += 1
            elif change == "right":
                p["arms"][1]["artifact"] = "01"*32
            elif change == "binary":
                row["checks"]["triton"]["execution"]["binary"] = "02"*32
            else:
                row["spec"][change] = {}
            with self.subTest(change=change), self.assertRaises(ValueError):
                study.verify_direct(row, plan, summary)
