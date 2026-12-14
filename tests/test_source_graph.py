import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import torch

from kernalagent import source_task
from kernalagent.activity import activity_stats, attribute
from kernalagent.experiment import load_object, save_result
from kernalagent.pair import fingerprint
from kernalagent.source_graph import analyze, references
from kernalagent.source_runtime import load_entry, profile_entry
from kernalagent.workbench import Workbench, export_source_zip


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
    def profile(self, expression):
        code = "import torch\ndef helper(x): return x.sigmoid()\ndef entry(x):\n    " + expression
        path = Path("entry.py")
        fn = load_entry(code, path, "entry")
        x = torch.randn(16, 32, device="cuda")
        case = {"name": "visible", "args": [{"shape": [16, 32], "dtype": "float32"}]}
        profile = profile_entry(fn, path, (x,), graph=True)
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
                    self.assertTrue(next(o for o in scene["opportunities"] if o["kind"] == "reuse")["overlaps"])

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
        _, scene, profile = self.profile("return x.clone().relu_()")
        self.assertFalse(scene["complete"])
        self.assertIn("mutable", scene["limitations"][0])
        self.assertTrue(profile["rows"])
        self.assertFalse(scene["opportunities"])

    def test_epilogue_excludes_matmul(self):
        _, scene, profile = self.profile("return torch.nn.functional.silu(x @ x.T + 0.25)")
        (item,) = scene["opportunities"]
        self.assertEqual(item["kind"], "epilogue")
        self.assertNotIn("n2", item["affected"])
        main = next(r for r in profile["rows"] if r["node"] == "n2")
        self.assertEqual(item["matrix_us_per_call"], main["cuda_us"] / profile["repeats"])
        self.assertFalse(set(main["activity_ids"]) & set(item["activity_ids"]))

    def test_resealed_tampering(self):
        with tempfile.TemporaryDirectory() as folder:
            service = Workbench(folder)
            uid = uuid4().hex
            with patch("kernalagent.workbench.subprocess.Popen"):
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
            source_task.run_source(root, job, files / "source.py", files / "inputs.json")
            export_source_zip(root)
            originals = {name: load_object(root / name) for name in ("profile.json", "selection.json", "summary.json")}
            for attack in ("node", "activity", "duplicate", "amount", "ranking", "reference", "dependency"):
                docs = copy.deepcopy(originals)
                profile = docs["profile.json"]["result"][0]
                scene = docs["selection.json"]["result"]["analysis"]["visible"]
                row = profile["rows"][0]
                match attack:
                    case "node":
                        row["node"] = "absent"
                    case "activity":
                        row["activity_ids"] = [9999]
                    case "duplicate":
                        row["activity_ids"].append(row["activity_ids"][-1])
                    case "amount":
                        row["cuda_us"] += 10
                    case "ranking":
                        scene["opportunities"].reverse()
                    case "reference":
                        scene["opportunities"][0]["evidence"] = ["missing"]
                    case "dependency":
                        profile["graph"]["nodes"][1]["arguments"][0][0]["ref"] = "n99.0"
                scene["profile_sha256"] = fingerprint(profile)
                docs["summary.json"]["selection"] = docs["selection.json"]["result"]
                for name, record in docs.items():
                    if name != "summary.json":
                        record["sha256"] = fingerprint(record["result"])
                    save_result(root / name, record)
                with self.subTest(attack=attack), self.assertRaises(ValueError):
                    export_source_zip(root)
