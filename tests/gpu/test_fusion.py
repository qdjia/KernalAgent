"""Run Kineto in fresh workers, including the restart at a committed GPU pair."""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import torch

from benchmarks.evaluate_schedule import summarize
from benchmarks.evaluate_agent import LLAMA
from kernelagent.agent.runner import run_source
from kernelagent.agent.model_api import ChatBackend, ModelReply
from kernelagent.benchmarking.experiment import load_object, save_result
from kernelagent.benchmarking.pair import fingerprint
from kernelagent.capture.replay import restore_capture
from kernelagent.evidence.archive import export_source_zip
from kernelagent.evidence.verify import open_source_evidence
from kernelagent.optimization import reduction
from kernelagent.optimization.fusion import emit, lower, program_key
from kernelagent.runtime import deployment, inductor, trials
from kernelagent.runtime.inputs import load_entry
from kernelagent.runtime.triton import Direct
from kernelagent.workbench.service import Workbench
from tests.gpu import isolated_profile
from tests.support.compiler import synthetic_clock, synthetic_samples


def worker(root, uid, stage):
    service = Workbench(root)
    job = service.read_job(uid)
    folder = service.job_dir(uid)
    args = service.run_dir(uid), job, folder / "source.py", folder / "inputs.json"
    write = trials.save_result

    if stage.startswith("schedule/"):
        # Real compilation and launches, synthetic times to force both screens and Final.
        boundary = stage.removeprefix("schedule/")

        def timed(fn, inputs, settings, **kwargs):
            for _ in range(inductor.calls_per_arm(settings)):
                fn(*inputs)
            torch.cuda.synchronize()
            ms = 4 if fn.__code__.co_filename.endswith("original.py") else (
                1 if any(k.endswith("_b128") for k in fn.__globals__) else 2)
            return synthetic_samples(ms, settings, **kwargs)

        def crash(path, record):
            write(path, record)
            if path.relative_to(args[0]).as_posix() == boundary:
                raise InterruptedError

        def complete(self, role, settings, prompt, payload):
            key = next(iter(payload["actions"]))
            row = payload["actions"][key]
            second = "result" in payload["facts"]
            return ModelReply(json.dumps(dict(action=key, hypothesis=row["hypotheses"][0],
                                              fact_ids=row["ops"][:1] + (["result"] if second else []),
                                              assessment="supported" if second else "untested")), {})

        with patch.object(ChatBackend, "source", "scripted"), patch.object(ChatBackend, "complete", complete), patch.object(trials, "save_result", crash), patch.object(
                deployment, "launch", return_value=dict(failure="unavailable", kind="no_cuda", stage="setup")):
            try:
                with synthetic_clock():
                    run_source(*args, measure=timed)
            except InterruptedError:
                return
            if boundary != "finish":
                raise AssertionError(f"missed boundary {boundary}")
        return

    def interrupt(path, data):
        write(path, data)
        if path.stem == stage:
            raise InterruptedError

    if stage in ("visible-aa-candidate-1", "check-visible"):
        with patch.object(trials, "save_result", interrupt):
            try:
                run_source(*args)
            except InterruptedError:
                return
            raise AssertionError(f"expected a real committed stage: {stage}")
    initialize = Direct.__init__

    def faulty(self, fn, name):
        initialize(self, fn, name)
        launch = fn.__globals__["_launch"]
        fn.__globals__["_launch"] = lambda *args: launch(*args) + 1

    with patch.object(Direct, "__init__", faulty if stage == "fault" else initialize):
        run_source(*args)


@unittest.skipUnless(torch.cuda.is_available() and find_spec("triton"), "CUDA and Triton required")
class FusionTests(unittest.TestCase):
    def test_feedback_schedule_crash_sequence(self):
        source = "def op(x): return (x.sigmoid() * x + x) * 0.5\n"
        scenes = [dict(name=name, seed=n, args=[dict(shape=[n,129], dtype="float16", device="cuda")])
                  for name,n in (("visible",31), ("selection",241), ("final",111))]
        settings = dict(scenarios=scenes[:2], final=scenes[2], warmup=2, samples=5, block_size=2, rounds=2)
        with tempfile.TemporaryDirectory() as tmp:
            service = Workbench(tmp)
            uid = uuid4().hex
            with patch("kernelagent.workbench.service.subprocess.Popen"), patch.dict("os.environ", KERNELAGENT_PLANNER_MODEL="scripted"):
                service.submit_source(uid, "op.py", source, json.dumps(settings), "op", "test", backend="triton",
                                      kernel_search="feedback", expected_calls=1000000, calibrate=True, agent="feedback")
            root = service.run_dir(uid)
            saved = {}
            for phase in ("pairs/pilot-2-aa-baseline-1.json", "check-agent-1.json", "trials/01/choice.json", "trials/01/check-visible.json",
                          "trials/01/pairs/visible-ab-compare-1.json", "trials/01/feedback.json",
                          "check-agent-2.json", "trials/02/choice.json", "trials/02/check-visible.json",
                          "trials/02/pairs/visible-aa-candidate-1.json", "pairs/direct-ab-compare-1.json",
                          "freeze.json", "check-winner.json", "check-final.json", "finish"):
                subprocess.run([sys.executable, "-m", "tests.gpu.test_fusion", tmp, uid, "schedule/"+phase], check=True)
                for path, record in saved.items():
                    self.assertEqual((path.stat().st_mtime_ns, path.read_bytes()), record)
                if phase != "finish":
                    path = root / phase
                    saved[path] = path.stat().st_mtime_ns, path.read_bytes()
                if phase == "pairs/direct-ab-compare-1.json":
                    # Fork the same committed prefix. A failed reload must veto even the parent.
                    with tempfile.TemporaryDirectory() as branch:
                        shutil.copytree(tmp, branch, dirs_exist_ok=True)
                        fork = Workbench(branch).run_dir(uid)
                        for restart in ("fault", "resume"):
                            subprocess.run([sys.executable, "-m", "tests.gpu.test_fusion", branch, uid, restart], check=True)
                            rejected = load_object(fork / "summary.json")
                            self.assertEqual(rejected["stop"], "direct_restart_failed")
                            self.assertEqual(rejected["completed_pairs"], 17)
                            self.assertEqual(rejected["remaining_budget"], 13)
                            self.assertFalse(rejected["recommended"])
                            self.assertEqual(rejected["attempts"][-1]["direct"]["failure"]["kind"], "numeric")
                        export_source_zip(fork)
            summary = load_object(root / "summary.json")
            self.assertEqual(summary["completed_pairs"], 30)
            self.assertEqual(summary["remaining_budget"], 0)
            self.assertEqual(summary["compiler"]["plans"], 2)
            self.assertEqual(summary["reused_turns"], [1, 2])
            self.assertEqual([d["audit"]["status"] for d in summary["agent_decisions"]], ["validated"] * 2)
            self.assertEqual(summary["costs"]["planner"]["model_calls"], 2)
            self.assertEqual(summary["compiler"]["direct_pairs"], 6)
            self.assertEqual(summary["deployment"]["config"]["block"], 128)
            self.assertEqual(summary["selected"], summary["frozen_winner"])
            self.assertTrue(summary["selected"].endswith("_b128"))
            self.assertIsNone(summary["search_wall_ms"])
            export_source_zip(root)
            self.assertEqual(summary["pilot"]["pairs"], 2)
            self.assertEqual(summary["process_scope"], "after_winner")
            records = [("op", 0, "feedback", True, summary),
                       ("op", 1, "feedback", True, dict(summary, search_wall_ms=1234))]
            totals = summarize(records)["feedback"]
            self.assertEqual((totals["known_search"], totals["unknown_search"], totals["pairs"]), (1, 1, 60))
            self.assertIsNone(totals["search_ms"])
            self.assertEqual(totals["known_search_ms"], 1234)
            for section, field, bad in (
                    *((None, "reused_pairs", count) for count in (False, 29, 40000)),
                    ("pilot", "wall_ms", 0), ("compiler", "prepare_ms", 0),
                    ("deployment", "fresh_process", {"scope": "same_cache_estimate"})):
                changed = deepcopy(summary)
                (changed[section] if section else changed)[field] = bad
                save_result(root / "summary.json", changed)
                with self.subTest(field=field, value=bad), self.assertRaises(ValueError):
                    export_source_zip(root)
            save_result(root / "summary.json", summary)
            for name, key in (("trials/02/choice.json", "decision"), ("trials/02/check-visible.json", "execution"),
                              ("check-agent-2.json", "audit"), ("check-direct.json", "pairs"),
                              ("check-winner.json", "selected")):
                path = root/name
                original = path.read_bytes()
                data = load_object(path)
                value = data["result"][key]
                if key == "execution":
                    value["block"] = 256
                elif key == "decision":
                    value["parent"] = "other"
                elif key == "pairs":
                    value[-1]["arms"][0]["artifact"] = "00"*32
                elif key == "audit":
                    value["output"]["fact_ids"] = ["selection/op-1"]
                else:
                    data["result"][key] = summary["attempts"][0]["candidate_id"]
                data["sha256"] = fingerprint(data["result"])
                save_result(path, data)
                with self.subTest(name=name), self.assertRaises(ValueError):
                    export_source_zip(root)
                path.write_bytes(original)

    @isolated_profile
    def test_entry_and_argument_namespace(self):
        from kernelagent.runtime.inputs import profile_entry

        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            path = Path(tmp) / "op.py"
            inputs = (torch.randn(513, device="cuda"), torch.randn(513, device="cuda"))
            for name in ("any", "zip", "torch", "triton", "tl", "libdevice", "_launch", "_prepare", "ValueError"):
                source = f"def {name}(_launch, tl): return (_launch.sigmoid() * _launch + tl) * 0.5\n"
                path.write_text(source)
                base = load_entry(source, path, name)
                if name == "any":
                    graph = profile_entry(base, path, inputs, graph=True)["graph"]
                with self.subTest(name=name):
                    program = lower(source, name, graph)
                    code = emit(program)
                    self.assertEqual(emit(program), code)
                    output = Path(tmp) / f"{name}.py"
                    output.write_text(code)
                    fn = load_entry(code, output, name, kernel=f"test_{name}")
                    for n in (513, 17):
                        a, b = (v[:n].clone() for v in inputs)
                        expected = base(a, b)
                        result = fn(_launch=a, tl=b)
                        torch.testing.assert_close(result, expected)
                        self.assertNotIn(result.data_ptr(), (a.data_ptr(), b.data_ptr()))
                        self.assertTrue(torch.equal(a, inputs[0][:n]) and torch.equal(b, inputs[1][:n]))

    @isolated_profile
    def test_row_programs_across_shapes_and_rounding(self):
        from kernelagent.runtime.inputs import OutputMismatch, checked_call, profile_entry

        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            path = Path(tmp) / "op.py"

            def generate(expr, args, params="x, w, r"):
                source = f"import torch\ndef op({params}): return {expr}\n"
                path.write_text(source)
                base = load_entry(source, path, "op")
                graph = profile_entry(base, path, args, graph=True)["graph"]
                plan = lower(source, "op", graph, config=reduction.CONFIG)
                return base, emit(plan), "_ka_" + program_key(plan)

            def compile_fn(code, key):
                target = path.with_name(f"{key}.py")
                target.write_text(code)
                return load_entry(code, target, "op", kernel=key)

            def tensors(b, n, dtype):
                return tuple(torch.randn(shape, dtype=dtype, device="cuda")
                             for shape in ((b, n), (n,), (b, 1)))

            settings = dict(rtol=.001, atol=.0001)
            boundary = torch.tensor([[2048., -2049.], [1., 2.], [65504., -65504.],
                                     [2048., 0.125]], device="cuda")
            for op in ("sum", "mean"):
                for dtype, kw in ((torch.float32, ", dtype=torch.float16"), (torch.float16, ", dtype=torch.float32"),
                                  (torch.float32, ""), (torch.float16, "")):
                    x = boundary.to(dtype)
                    with self.subTest(op=op, dtype=dtype, kw=kw):
                        base, code, key = generate(f"(x+1).{op}(-1, True{kw})", (x,), "x")
                        fn = compile_fn(code, key)
                        torch.testing.assert_close(fn(x), base(x), rtol=0, atol=0)
                        if dtype == torch.float32 and kw:
                            broken = code.replace("mask, v1.to(tl.float16).to(tl.float32),", "mask, v1,")
                            check = trials.check_candidate(base, compile_fn(broken, key), (x,), settings)
                            self.assertEqual(check["kind"], "numeric")

            for expr in ("x + x.half().sum(-1, True, dtype=torch.float32)",
                         "x * (x.abs().mean(1, True).half().float() + 1e-6).reciprocal()"):
                x = torch.tensor([[0., 0., 0.], [2049., -2048., .125]], device="cuda")
                base, code, key = generate(expr, (x,), "x")
                torch.testing.assert_close(compile_fn(code, key)(x), base(x), **settings)

            def feature_first(m, n):
                matrix, feature, row = tensors(m, n, torch.float32)
                return feature, matrix, row

            for expr in ("((z + a).abs() + 0.625).sum(-1, True) * b - z",
                         "(z - a).square().mean(1, True) + (z * b).relu()"):
                base, code, key = generate(expr, feature_first(7, 513), "a, z, b")
                fn = compile_fn(code, key)
                for shape in ((1, 1), (1, 17), (9, 1), (8, 513), (19, 257)):
                    args = feature_first(*shape)
                    torch.testing.assert_close(fn(*args), base(*args), **settings)
                # At width one a second matrix could be a row scalar or a full input.
                args = feature_first(5, 1)
                base, code, key = generate(expr, args, "a, z, b")
                fn = compile_fn(code, key)
                torch.testing.assert_close(fn(*args), base(*args), **settings)
                w, z, _ = feature_first(5, 7)
                with self.assertRaises(ValueError):
                    fn(w, z, z.clone())

            for expr in ("(x+1).sum(x.ndim-1, True)", "x.sum(-1, True) + x.mean(-1, True)"):
                with self.subTest(expr=expr), self.assertRaises(ValueError):
                    generate(expr, (boundary,), "x")

            for dtype in (torch.float32, torch.float16):
                args = tensors(7, 769, dtype)
                expr = "x + ((x.float()+w+1).square().mean(-1, True)+1).rsqrt() * r"
                base, code, key = generate(expr, args)
                fn = compile_fn(code, key)
                for seed, shape in enumerate(((1, 1), (7, 128), (256, 768), (127, 769), (513, 1024), (9, 2048), (3, 4096))):
                    torch.manual_seed(seed)
                    x, w, r = tensors(*shape, dtype)
                    x[:3] = 0
                    x[1:2] = 1e-6
                    x[2:3] = -300
                    actual = fn(x, w, r)
                    torch.testing.assert_close(actual, base(x, w, r), **settings)
                    self.assertNotEqual(actual.data_ptr(), x.data_ptr())
                x, w, r = args
                for bad in ((x.t().contiguous().t(), w, r), (x, w[:-1], r), (x, w, w), tensors(1, 4097, dtype)):
                    with self.assertRaises(ValueError):
                        fn(*bad)
                for old, wrong in (("width * 1.0", "BLOCK * 1.0"), ("tl.where(mask,", "tl.where(col >= 0,"),
                                   ("p1 + col, mask, other=0.", "p1 + row")):
                    with self.subTest(fault=wrong):
                        bad = compile_fn(code.replace(old, wrong), key)
                        self.assertEqual(trials.check_candidate(base, bad, args, settings)["kind"], "numeric")
                bad = compile_fn(code.replace("num_warps=4", "num_warps=8"), key)
                check, _ = inductor.prepare(base, bad, args, dict(settings, kernel=key), "test")
                self.assertEqual(check["kind"], "dispatch_mismatch")

            args = tensors(5, 513, torch.float32)
            for expr in ("(x+w).exp().sum(1, True)*r", "x + r * ((x+w).abs().mean(1, True)+1).sqrt().reciprocal()"):
                base, code, key = generate(expr, args)
                fn = compile_fn(code, key)
                check, _ = inductor.prepare(base, fn, args, dict(settings, kernel=key), "test")
                self.assertTrue(check["passed"], check)
                case = dict(args=[dict(shape=list(x.shape)) for x in args])
                inductor.validate_preparation(check, "test", case=case, kernel=key)
                for k in ("width", "block", "grid", "num_warps", "activity"):
                    changed = dict(check, execution=dict(check["execution"], **{k: 0}))
                    with self.assertRaises(ValueError):
                        inductor.validate_preparation(changed, "test", case=case, kernel=key)

            base, code, key = generate("x + (x.half().float()-x).sum(-1,True)*100", args)
            fn = compile_fn(code, key)
            torch.testing.assert_close(fn(*args), base(*args), **settings)
            bad = compile_fn(code.replace(".to(tl.float16)", ""), key)
            self.assertEqual(trials.check_candidate(base, bad, args, settings)["kind"], "numeric")
            for expr in ("x / x.mean(1, True)", "x + x.half().square().float().mean(1, True)"):
                base, code, key = generate(expr, args)
                for value in (float("nan"), float("inf"), 0 if "/" in expr else 300):
                    with self.assertRaises(OutputMismatch):
                        checked_call(compile_fn(code, key), (torch.full_like(args[0], value), *args[1:]))

    @isolated_profile
    def test_dependent_row_reductions(self):
        from kernelagent.runtime.inputs import OutputMismatch, checked_call, profile_entry

        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            source_path = Path(tmp)/"input.py"
            settings = dict(rtol=.001, atol=.0001)

            def build(source, args):
                source_path.write_text(source)
                base = load_entry(source, source_path, "mix")
                graph = profile_entry(base, source_path, args, graph=True)["graph"]
                plan = lower(source, "mix", graph, config=reduction.CONFIG)
                key = "_ka_" + program_key(plan)
                code = emit(plan)

                def compile_fn(old="", new=""):
                    changed = code.replace(old, new)
                    if old:
                        self.assertNotEqual(changed, code)
                    target = Path(tmp)/(fingerprint(changed)[:16]+".py")
                    target.write_text(changed)
                    return load_entry(changed, target, "mix", kernel=key)

                return base, compile_fn

            for dtype in (torch.float32, torch.float16):
                source = ("def mix(a):\n    t = a.float()\n    u = (t - t.amax(-1, True)).exp()\n"
                          "    return (u / u.sum(-1, True))" + (".half()" if dtype == torch.float16 else ""))
                base, compile_fn = build(source, (torch.randn(7, 513, device="cuda", dtype=dtype),))
                fn = compile_fn()
                for seed, width in enumerate((1, 127, 128, 513, 768, 1024, 1025, 2048, 4096)):
                    torch.manual_seed(seed)
                    x = torch.randn(8, width, device="cuda", dtype=dtype)
                    x[0], x[1], x[2] = 0, -4, -x[2].abs()-200
                    x[3] += 1000
                    x[4] -= 1000
                    x[5, :2] = 20
                    x[5, 0] -= .0001
                    x[6, -1] = 100
                    for sample in (x, x[-1:], -x):
                        actual = fn(sample)
                        refs = (base(sample), sample.float().softmax(-1).to(dtype), sample.double().softmax(-1).to(dtype))
                        for ref in refs:
                            torch.testing.assert_close(actual, ref, **settings)
                        self.assertTrue((actual >= 0).all())
                        self.assertNotEqual(sample.data_ptr(), actual.data_ptr())
                        torch.testing.assert_close(actual.float().sum(1), torch.ones_like(sample[:, 0]).float(), **settings)
                for bad in (float("inf"), -float("inf"), float("nan")):
                    with self.assertRaises(OutputMismatch):
                        checked_call(fn, (torch.full_like(x, bad),))

            base, compile_fn = build(source.removesuffix(".half()"), (x.float(),))
            for old, new in (('-float("inf")', '0.0'), ('tl.where(mask, v3, 0.0)', 'v3'), ('v0 - v1', 'v0 - 0.0')):
                with self.subTest(fault=old), self.assertRaises(AssertionError):
                    data = x[:, :127].float().contiguous()
                    torch.testing.assert_close(compile_fn(old, new)(data), base(data), **settings)

            # Held-back shape and argument order. Row statistics feed an unnormalised output.
            source = ("def mix(g, m, offset):\n    h = m - offset\n    a = h - h.amax(1, True)\n"
                      "    return (a.square().mean(-1, True) + 0.25) * g - a")
            args = tuple(torch.randn(size, device="cuda") for size in ((311,), (23, 311), (23, 1)))
            base, compile_fn = build(source, args)
            torch.testing.assert_close(compile_fn()(*args), base(*args), **settings)
            for expr in ("a.amax(0, True) + a", "a.max(-1, True).indices + a", "a.amax(-1, True) + a.sum(-1, True)",
                         "a + (a + (a-a.amax(1,True)).sum(1,True)).mean(1,True)"):
                with self.subTest(expr=expr), self.assertRaises(ValueError):
                    build("def mix(a): return " + expr, (args[1],))

    @torch.no_grad()
    def test_graph_input_refresh(self):
        from kernelagent.benchmarking.graph_replay import capture
        from kernelagent.runtime.inputs import OutputMismatch

        x = torch.randn(4, 129, device="cuda")
        y = x + 1
        settings = dict(atol=.0001, rtol=.001)
        ops, setup = capture(torch.sin, torch.sin, (x,), (y,), settings)
        self.assertEqual(len(setup["errors"]), 3)
        torch.testing.assert_close(ops["graph_copy"](y), y.sin())
        torch.testing.assert_close(ops["graph"](x), y.sin())
        with patch.object(torch.cuda.CUDAGraph, "replay", lambda self: None), self.assertRaises(OutputMismatch):
            capture(torch.sin, torch.sin, (x,), (y,), settings)

    @unittest.skipUnless(find_spec("transformers"), "Transformers required")
    @torch.no_grad()
    def test_upstream_and_captured_rmsnorm(self):
        from transformers.models.llama.modeling_llama import LlamaRMSNorm

        lifted = load_entry("import torch\n" + LLAMA, "<lifted>", "op")
        rng = torch.Generator(device="cuda").manual_seed(71)
        for width in (769, 2048):
            for dtype in (torch.float16, torch.float32):
                layer = LlamaRMSNorm(width).to(device="cuda", dtype=dtype)
                x = torch.randn((17, width), generator=rng, device="cuda", dtype=dtype)
                unweighted = (x.float() * (x.float().square().mean(-1, True) + 1e-6).rsqrt()).to(dtype)
                self.assertTrue(torch.equal(layer(x), unweighted))
                layer.weight.normal_(generator=rng)
                self.assertTrue(torch.equal(layer(x), lifted(x, layer.weight)))

        archive = Path(__file__).resolve().parents[2] / "portfolio/source-rmsnorm/evidence.zip"
        with open_source_evidence(archive) as (folder, _):
            for case in load_object(folder / "input-spec.json")["scenarios"]:
                (x, weight, eps), expected = restore_capture(case["capture"])
                layer = LlamaRMSNorm(x.shape[-1], eps=eps).to(x)
                layer.weight.copy_(weight)
                self.assertTrue(torch.equal(layer(x), expected))

    def test_committed_launches_and_persistent_restart_veto(self):
        def scene(name, seed):
            return dict(name=name, seed=seed, args=[dict(shape=[257, 129], dtype="float32", device="cuda")])

        source = "import torch\ndef mix(t): return t.sigmoid() * t + 0.125\n"
        spec = dict(scenarios=[scene("visible", 7), scene("selection", 11)], final=scene("final", 13),
                    warmup=2, samples=5, block_size=2, rounds=2)
        for backend, stage, boundary, code in (
                ("auto", "resume", "visible-aa-candidate-1", source),
                ("triton", "fault", "visible-aa-candidate-1", source),
                ("triton", "resume", "check-visible", source),
                ("triton", "resume", "visible-aa-candidate-1", "def mix(t): return t + (t+1).mean(-1, True)\n")):
            with self.subTest(backend=backend, boundary=boundary), tempfile.TemporaryDirectory() as root:
                uid = uuid4().hex
                service = Workbench(root)
                with patch("kernelagent.workbench.service.subprocess.Popen"):
                    service.submit_source(uid, "op.py", code, json.dumps(spec), "mix", "test", backend=backend,
                                          max_candidates=1, compile_budget=1)
                cmd = [sys.executable, "-m", "tests.gpu.test_fusion", root, uid]
                subprocess.run([*cmd, boundary], check=True)
                run = service.run_dir(uid)
                committed = next(run.rglob(f"{boundary}.json"))
                before = committed.read_bytes(), committed.stat().st_mtime_ns
                subprocess.run([*cmd, stage], check=True)
                summary = load_object(run / "summary.json")
                self.assertEqual(before, (committed.read_bytes(), committed.stat().st_mtime_ns))
                self.assertEqual(summary["compiler"]["restarts"], 1)
                self.assertEqual(summary["compiler"]["plans"], 1)
                trial, = summary["attempts"]
                self.assertEqual(trial["correctness"]["visible"]["execution"]["actual"], "triton")
                if stage == "fault":
                    self.assertEqual(trial["restart_failure"]["kind"], "numeric")
                    self.assertEqual(summary["completed_pairs"], 3)
                    self.assertFalse(summary["recommended"])
                    self.assertFalse((run / "candidate.py").exists())
                    subprocess.run([*cmd, "resume"], check=True)
                    self.assertEqual(load_object(run / "summary.json"), summary)
                    self.assertEqual(summary["final_validation"], {"status": "skipped_no_winner"})
                    save_result(run / "summary.json", dict(summary, deployment={"scope": "same_cache_estimate"}))
                    with self.assertRaises(ValueError):
                        export_source_zip(run)
                    save_result(run / "summary.json", summary)
                else:
                    self.assertIn(summary["completed_pairs"], (6, 12))
                    self.assertEqual(summary["reused_pairs"], 0 if boundary == "check-visible" else 3)
                export_source_zip(run)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        unittest.main()
    else:
        worker(*sys.argv[1:])
