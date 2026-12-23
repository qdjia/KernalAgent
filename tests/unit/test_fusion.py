"""The lowering and the evidence contract need no compiler or device."""
import unittest
from copy import deepcopy
from unittest.mock import patch

from benchmarks import evaluate_triton as study
from kernelagent.agent.search import next_turn
from kernelagent.agent.feedback import schedule_revision
from kernelagent.benchmarking.costs import research_break_even
from kernelagent.benchmarking.pair import fingerprint
from kernelagent.optimization.fusion import SCHEDULED, configured, emit, lower, revise
from kernelagent.runtime import inductor as engine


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
        fresh["estimate"]["break_even_calls"] = None
        self.assertIsNone(research_break_even(row))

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
