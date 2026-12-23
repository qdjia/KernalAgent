from kernelagent.agent import runner
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import torch

from kernelagent.runtime import trials as source_task
from kernelagent.analysis.activity import activity_stats, attribute
from kernelagent.benchmarking.experiment import load_object, save_result
from kernelagent.benchmarking.pair import fingerprint
from kernelagent.analysis.graph import analyze, references
from kernelagent.runtime.inputs import inputs_for, load_entry, profile_entry
from kernelagent.evidence.archive import export_source_zip
from kernelagent.workbench.service import Workbench
from tests.gpu import isolated_profile


class ActivityTests(unittest.TestCase):
    def test_shared_scopes_and_ambiguous_launch(self):
        def event(kind, name, ts, dur, **args):
            return dict(cat=kind, ph="X", name=name, ts=ts, dur=dur, tid=0, pid=0, args=args)

        events = [
            event("user_annotation", "a", 0, 8),
            event("user_annotation", "b", 1, 5),
            event("cuda_runtime", "launch", 2, 1, correlation=10),
            event("cuda_runtime", "launch", 7, 1, correlation=11),
            event("kernel", "same", 20, 6, correlation=10),
            event("kernel", "same", 21, 5, correlation=11) | {"tid": 1},
            event("gpu_memcpy", "copy", 22, 2, correlation=11),
        ]
        trace = attribute(events, {"a", "b"})
        ids = [i for row in trace["scopes"].values() for i in row["activity_ids"]]
        self.assertEqual(ids.count(0), 2)
        stats = activity_stats(trace["activities"], ids)
        self.assertEqual(
            (stats["kernel_count"], stats["kernel_us"], stats["gpu_span_us"], stats["copy_us"]), (2, 11, 6, 2)
        )
        trace = attribute(events + [event("cuda_runtime", "launch", 9, 1, correlation=10)], {"a", "b"})
        self.assertIn("ambiguous_scopes", trace["activities"][0])
        self.assertNotIn(0, trace["scopes"]["a"]["activity_ids"])
        self.assertIsNone(trace["scopes"]["a"]["kernel_us"])


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class GraphTests(unittest.TestCase):
    def profile(self, expression, *, version=2, layout="contiguous"):
        code = "import torch\ndef helper(x): return x.sigmoid()\ndef entry(x):\n    " + expression
        path = Path("entry.py")
        fn = load_entry(code, path, "entry")
        case = {"name": "visible", "args": [{"shape": [16, 32], "dtype": "float32", "layout": layout}], "seed": 17}
        inputs, _ = inputs_for(case)
        profile = profile_entry(fn, path, inputs, graph=True, graph_version=version)
        for i, row in enumerate(profile["rows"], 1):
            row.update(id=f"visible/op-{i}", expression=code.splitlines()[row["line"] - 1].strip())
        graph = profile["graph"]
        scene = analyze(profile, case, [], code.splitlines())
        self.assertEqual(scene, analyze(json.loads(json.dumps(profile)), case, [], code.splitlines()))
        return graph, scene, profile

    def test_helper_multi_output_and_shared_values(self):
        graph, scene, _ = self.profile("a,b=x.max(-1); y=helper(a); return y+y, y*a, b")
        self.assertTrue(scene["complete"])
        self.assertEqual(graph["nodes"][0]["outputs"], ["n1.0", "n1.1"])
        self.assertTrue(scene["values"]["n1.1"]["returned"])
        self.assertEqual(graph["nodes"][1]["line"], 2)
        self.assertEqual(list(references(graph["nodes"][2]["arguments"])), ["n2.0", "n2.0"])
        self.assertEqual(scene["values"]["n2.0"]["consumers"], ["n3", "n4"])
        self.assertEqual(scene["opportunities"], [])

    def test_reuse_semantics(self):
        for expr, expected in [
            ("return x.tanh()+x.tanh()", True),
            ("return x.half()+x.half()", True),
            ("return x.pow(2)+x.pow(3)", False),
            ("return x.tanh(),x.tanh()", False),
            ("return torch.rand_like(x)+torch.rand_like(x)", False),
            ("return x.sin()+x.cos()", False),
        ]:
            with self.subTest(expr=expr):
                graph, scene, profile = self.profile(expr)
                self.assertEqual("reuse" in {o["kind"] for o in scene["opportunities"]}, expected)
                a, b = graph["nodes"][:2]
                self.assertNotEqual(a["id"], b["id"])
                rows = {r["node"]: r for r in profile["rows"]}
                self.assertTrue(set(rows["n1"]["activity_ids"]).isdisjoint(rows["n2"]["activity_ids"]))
                if expected:
                    self.assertEqual(a["operator"], b["operator"])
                    self.assertEqual(a["line"], b["line"])
                    reuse = next(o for o in scene["opportunities"] if o["kind"] == "reuse")
                    if "half" in expr:
                        self.assertEqual(scene["opportunities"], [reuse])
                        self.assertEqual(reuse["potential_bytes"], 1024)
                    else:
                        (joint,) = reuse["alternatives"].values()
                        self.assertEqual(joint, {"activities": rows["n2"]["activity_ids"], "tensors": ["n2.0"]})

    def test_user_containers_roundtrip(self):
        for expr, expected in [
            ("x", ["i0"]),
            ("x,x", ["i0", "i0"]),
            ("[x,x.sin()]", ["i0", "n1.0"]),
            ('{"ref":x}', ["i0"]),
            ('{"ref":"i0"}', []),
            ('{"ref":"n1.0"}', []),
            ('{"ref":{"ref":x}}', ["i0"]),
            ('{"scores":{"ref":x.sin()}}', ["n1.0"]),
            ('{"a":x,"b":x,"c":[x.cos(),None]}', ["i0", "i0", "n1.0"]),
            ('{"type":"tensor","value":x}', ["i0"]),
            ('{"result":(x,{"value":x.relu()})}', ["i0", "n1.0"]),
            ('{"id":0,"ref":x.sigmoid()*x,"tensor":[None,True],"node":1.5,"outputs":"n3.0"}', ["n2.0"]),
        ]:
            with self.subTest(expr=expr):
                graph, scene, _ = self.profile("return " + expr)
                tree = json.loads(json.dumps(graph["returns"]))
                self.assertEqual(tree, graph["returns"])
                self.assertEqual(list(references(tree)), expected)
                self.assertEqual(scene["values"]["i0"]["return_count"], expected.count("i0"))
                if expr.startswith("{"):
                    self.assertIn("dict", tree)
                elif expr == "x,x":
                    self.assertIn("tuple", tree)
                elif expr.startswith("["):
                    self.assertIn("list", tree)

    def test_materialization_constraints(self):
        for expr, kinds in [("x,x.clone()", ["copy"]), ("x.half().float()", ["cast", "roundtrip"])]:
            with self.subTest(expr=expr):
                graph, scene, _ = self.profile("return " + expr)
                facts = [v["materialization"] for v in scene["values"].values() if "materialization" in v]
                self.assertEqual([item["kind"] for item in facts], kinds)
                self.assertTrue(facts[-1]["output_storage"])
                self.assertFalse(scene["opportunities"])
        graph, scene, _ = self.profile("return torch.cat([x, x[:1].expand_as(x)])")
        self.assertTrue(scene["complete"])
        self.assertEqual(graph["values"]["n2.0"]["stride"], [0, 1])
        _, scene, _ = self.profile("x=x[:,:16]; y=x.t(); return (x@y)+(y@x)")
        self.assertTrue(any("锚点" in note for note in scene["limitations"]))
        self.assertFalse(scene["opportunities"])

    @isolated_profile
    def test_view_copy_and_mutation_degradation(self):
        graph, scene, _ = self.profile("return x.permute(1,0)")
        self.assertEqual(graph["values"]["n1.0"]["stride"], [1, 32])
        self.assertTrue(scene["values"]["n1.0"]["input_storage"])
        self.assertFalse(scene["opportunities"])
        self.assertIsNone(scene["coverage"]["all"]["time_fraction"])
        _, scene, _ = self.profile("return x.permute(1,0).contiguous()")
        self.assertFalse(scene["values"]["n2.0"]["alias"])
        (item,) = scene["opportunities"]
        self.assertEqual((item["kind"], item["logical_bytes"]), ("layout", 2048))
        self.assertGreater(item["activity_us_per_call"], 0)
        self.assertEqual(item["potential_bytes"], 0)
        _, scene, profile = self.profile("return x.clone().relu_()")
        self.assertFalse(scene["complete"])
        self.assertIn("mutable", scene["limitations"][0])
        self.assertTrue(profile["rows"])
        self.assertFalse(scene["opportunities"])

    def test_versioned_layout_and_return_evidence(self):
        for version in (1, 2):
            with self.subTest(version=version):
                graph, scene, _ = self.profile("return x, x.clone()", version=version, layout="strided")
                self.assertEqual(graph["values"]["i0"]["stride"], [64, 2])
                self.assertEqual([r["kind"] for r in scene["opportunities"]], ["layout"] if version == 1 else [])
                self.assertEqual(isinstance(graph["returns"], dict), version == 2)

    def test_epilogue_excludes_matmul(self):
        _, scene, profile = self.profile("return torch.nn.functional.silu(x @ x.T + 0.25)")
        (item,) = scene["opportunities"]
        self.assertEqual(item["kind"], "epilogue")
        self.assertNotIn("n2", item["affected"])
        main = next(r for r in profile["rows"] if r["node"] == "n2")
        self.assertEqual(item["matrix_us_per_call"], main["cuda_us"] / profile["repeats"])
        self.assertFalse(set(main["activity_ids"]) & set(item["activity_ids"]))

    def test_nested_storage_contract(self):
        x = torch.randn(4, 8, device="cuda")
        spec = {"rtol": 0.001, "atol": 0.0001}

        def baseline(x):
            return {"a": x.clone(), "b": (x.clone(), x)}

        def shared(x):
            y = x.clone()
            return {"a": y, "b": (y, x)}

        for fn in (shared, lambda t: {"a": t, "b": (t.clone(), t)}, lambda t: {"a": t.clone(), "b": [t.clone(), t]}):
            self.assertFalse(source_task.check_candidate(baseline, fn, (x,), spec)["passed"])
        self.assertTrue(source_task.check_candidate(baseline, baseline, (x,), spec)["passed"])
        wrong = source_task.check_candidate(lambda t: (t.clone(), t.clone()), lambda t: (t.clone(),) * 2, (x,), spec)
        self.assertIn("output alias", wrong["reason"])
        for candidate in (
            lambda t: {"b": (t.clone(), t), "a": t.clone()},
            lambda t: {"a": t.clone()},
            lambda t: {**baseline(t), "c": None},
        ):
            with self.subTest(candidate=candidate):
                self.assertIn("keys", source_task.check_candidate(baseline, candidate, (x,), spec)["reason"])
        nested = source_task.check_candidate(lambda t: ({"z": t, "a": t},), lambda t: ({"a": t, "z": t},), (x,), spec)
        self.assertIn("order", nested["reason"])

    def test_output_comparison_by_dtype(self):
        spec = {"rtol": 0.001, "atol": 0.0001}
        for dtype, left, right, passed in (
            (torch.int64, [1000000], [1000001], False),
            (torch.int32, [42], [42], True),
            (torch.int32, [-2000000], [-2000001], False),
            (torch.int64, [2**53], [2**53 + 1], False),
            (torch.int64, [-2**63, 2**63-1], [-2**63+1, 2**63-2], False),
            (torch.int64, [-2**63], [2**63-1], False),
            (torch.uint8, [0], [255], False),
            (torch.bool, [True, True], [True, False], False),
            (torch.float32, [1], [1.0001], True),
            (torch.float32, [1], [1.01], False),
            (torch.complex64, [1j], [1.0001j], True),
            (torch.complex64, [1j], [1.1j], False),
            (torch.int64, [], [], True),
            (torch.float32, [], [], True),
        ):
            with self.subTest(dtype=dtype, left=left):
                a, b = (torch.tensor(v, dtype=dtype, device="cuda") for v in (left, right))
                result = source_task.check_candidate(lambda: a, lambda: b, (), spec)
                self.assertIs(result["passed"], passed)
                if not passed:
                    self.assertNotIn("max_abs_error", result)
                elif left != right:
                    self.assertGreater(result["max_abs_error"], 0)
        x = torch.ones(4, 4, device="cuda")
        for left, right in (
            ((x, x.long() + 1000000), (x, x.long() + 1000001)),
            (x.long(), x.int()), (x, x.T), (True, 1), (2**53, 2**53+1),
            (x, x * float("nan")), (x, x * float("inf")),
        ):
            with self.subTest(left=type(left)):
                self.assertFalse(source_task.check_candidate(lambda: left, lambda: right, (), spec)["passed"])

    def test_resealed_tampering(self):
        with tempfile.TemporaryDirectory() as folder:
            service = Workbench(folder)
            uid = uuid4().hex
            with patch("kernelagent.workbench.service.subprocess.Popen"):
                job = service.submit_source(
                    uid,
                    "op.py",
                    "def f(x): return x.sigmoid()+x.sigmoid()",
                    None,
                    None,
                    "test",
                    constraints={"x": {"shape": [16, 32]}},
                )
            root = service.run_dir(uid)
            files = service.job_dir(uid)
            runner.run_source(root, job, files / "source.py", files / "inputs.json")
            export_source_zip(root)
            originals = {name: load_object(root / name) for name in ("profile.json", "selection.json", "summary.json")}
            # Mutate one relation per copy and reseal every dependent checkpoint.
            attacks = {
                "input": {
                    "shape": [32, 16],
                    "stride": [0, 0],
                    "element_bytes": 8,
                    "offset": 2,
                    "dtype": "torch.int32",
                    "device": "cpu",
                    "contiguous": False,
                },
                "output": {"storage": "n3.0", "offset": False, "shape": [-1, 32], "stride": [1], "element_bytes": True},
                "row": {
                    "shapes": [[111, 222], [333, 444]],
                    "line": True,
                    "gpu_span_us": 0,
                    "node": "absent",
                    "activity_ids": [9999],
                    "kernel_count": True,
                    "cuda_us": 12345.6789,
                },
                "event": {"start_us": -1, "duration_us": -1, "correlation": False, "stream": -1},
                "candidate": {"origin": "existing_rule", "opportunities": [], "edits": [], "source_sha256": "fake"},
                "region": {"activity_us_per_call": 12345.6789, "evidence": ["missing"]},
                "graph": {"returns": {"ref": "unknown"}},
                "profile": {"graph_version": 1, "repeats": True},
            }
            changes = [(group, k, v) for group, fields in attacks.items() for k, v in fields.items()]
            for group, key, value in changes + [(k, None, None) for k in ("duplicate", "ranking", "dependency")]:
                docs = copy.deepcopy(originals)
                profile = docs["profile.json"]["result"][0]
                scene = docs["selection.json"]["result"]["analysis"]["visible"]
                graph = profile["graph"]
                row = profile["rows"][0]
                if group == "duplicate":
                    row["activity_ids"].append(row["activity_ids"][-1])
                elif group == "ranking":
                    scene["opportunities"].reverse()
                elif group == "dependency":
                    graph["nodes"][1]["arguments"][0][0]["ref"] = "n99.0"
                else:
                    targets = {
                        "input": graph["values"]["i0"],
                        "output": graph["values"]["n1.0"],
                        "row": row,
                        "event": profile["activities"][0],
                        "region": scene["opportunities"][0],
                        "candidate": docs["selection.json"]["result"]["eligible"][0],
                        "graph": graph,
                        "profile": profile,
                    }
                    targets[group][key] = value
                    if key == "stride" and group == "input":
                        targets[group]["contiguous"] = False
                scene["profile_sha256"] = fingerprint(profile)
                docs["summary.json"]["selection"] = docs["selection.json"]["result"]
                for name, record in docs.items():
                    if name != "summary.json":
                        record["sha256"] = fingerprint(record["result"])
                    save_result(root / name, record)
                with self.subTest(group=group, field=key), self.assertRaises(ValueError):
                    export_source_zip(root)


if __name__ == "__main__":
    unittest.main()
