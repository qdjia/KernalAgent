"""The lowering and the evidence contract need no compiler or device."""
import unittest

from kernelagent.benchmarking.pair import fingerprint
from kernelagent.optimization.fusion import emit, lower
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

    def test_explicit_unavailable_never_runs_another_backend(self):
        config = engine.policy("triton", 1000, 1, version=5)
        plan = dict(compiler=config, environment=dict(cuda=True, triton={}))
        plan["probe"] = engine.probe_plan(plan)
        result = engine.expand(dict(eligible=[dict(id="rewrite")], analysis={}), plan, [])
        self.assertEqual(result["eligible"], [])
        self.assertEqual(result["reason"], "triton_missing")
