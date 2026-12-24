import shutil
import tempfile
import unittest
from kernelagent.evidence.portfolio import expanded_evidence
from pathlib import Path
from unittest.mock import patch

from kernelagent.evidence.archive import redact
from kernelagent.workbench.service import (DEMO, PLANS, REPO, SOURCE_CALIBRATIONS, SOURCE_DEMOS,
                                          Workbench, preview_plan, read_results, read_round)

try:
    from streamlit.testing.v1 import AppTest
except ImportError:
    AppTest = None


class WorkbenchTests(unittest.TestCase):
    def test_preview_validates_budget_and_presents_verified_backends(self):
        preview = preview_plan("attention", 13)
        self.assertEqual((preview["initial"], preview["remaining"]), (12, 1))
        self.assertEqual([row["name"] for row in preview["scenarios"]], ["prefill", "decode"])
        self.assertFalse(preview["scenarios"][1]["backends"]["sdpa_flash"]["supported"])
        with self.assertRaisesRegex(ValueError, "12"):
            preview_plan("attention", 11)
        self.assertEqual([row["name"] for row in preview_plan("softmax")["scenarios"]], ["synthetic", "resnet18"])

    def test_repeated_submission_reuses_run_and_does_not_spawn_again(self):
        with tempfile.TemporaryDirectory(prefix="ka-") as folder, patch("kernelagent.workbench.service.subprocess.Popen") as spawn:
            app = Workbench(folder)
            first = app.submit("a" * 32, "attention", "Decode", "adaptive", 13)
            again = app.submit("a" * 32, "softmax", "different", "rules", 14)
            self.assertEqual(first, again)
            self.assertEqual(app.status(first["run_id"])["status"], "running")
            self.assertEqual(len(app.history()), 1)
            spawn.assert_called_once()

    def test_verification_rejects_tampering_and_redacts_credentials(self):
        with tempfile.TemporaryDirectory(prefix="ka-") as folder, expanded_evidence(DEMO) as original:
            copy = shutil.copytree(original, Path(folder) / "b")
            ref = "decode/ab/torch_builtin/3/complete.json"
            record, runs = read_round(copy, ref)
            self.assertEqual(len(runs), 2)
            raw = (copy / ref).parent / record["artifacts"][0]["file"]
            raw.write_bytes(raw.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                read_round(copy, ref)
            capture = copy / "inputs/decode/decode-sdpa.json"
            capture.write_bytes(capture.read_bytes() + b"\n")
            with patch.dict(PLANS, {"attention": copy / "plan.json"}):
                with self.assertRaisesRegex(ValueError, "input_sha256 differs"):
                    preview_plan("attention")
            (copy / "report.md").write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "manifest mismatch"):
                read_results(copy, verified_bundle=True)
        with patch.dict("os.environ", {"API_KEY": "test-secret"}):
            self.assertEqual(redact({"api_key": "test-secret", "error": "Bearer test-secret"}),
                             {"error": "Bearer [已脱敏]"})


@unittest.skipIf(AppTest is None, "Streamlit ui extra is required")
class WorkbenchAppTests(unittest.TestCase):
    def test_source_upload_paste_and_expert_modes(self):
        from io import BytesIO

        def upload(path):
            data = BytesIO(path.read_bytes())
            data.name, data.size = path.name, path.stat().st_size
            return data

        base = REPO / "examples/source/fused_softmax"
        app = AppTest.from_file(str(REPO / "src/kernelagent/workbench/app.py"), default_timeout=30)
        with patch("streamlit.file_uploader", side_effect=lambda label,type:upload(base.with_suffix("." + type))):
            app.run()
            self.assertFalse(app.exception)
            self.assertIn("logits", app.dataframe[0].value["参数"].values)
            app.selectbox[0].set_value("专家 JSON / 真实捕获").run()
            self.assertFalse(app.exception)
            self.assertTrue(any(item.value=="probabilities" for item in app.text_input))
        app.radio[0].set_value("粘贴源码").run()
        app.selectbox[0].set_value("自动推断").run()
        app.text_area[0].set_value("def first(x): return x.relu()\ndef second(z): return z.log()").run()
        self.assertFalse(app.exception)
        select=next(item for item in app.selectbox if item.label=="选择入口")
        select.set_value("second").run()
        self.assertFalse(app.exception)
        self.assertIn("z",app.dataframe[0].value["参数"].values)
        next(r for r in app.radio if r.label == "候选执行后端").set_value("triton").run()
        agent = next(b for b in app.selectbox if b.label == "授权发送源码和可见 GPU 事实")
        self.assertIsNone(agent.value)
        agent.set_value("feedback").run()
        self.assertFalse(any(b.label.endswith("生成补丁") for b in app.checkbox))
        next(r for r in app.radio if r.label == "Triton 调度").set_value("feedback").run()
        self.assertTrue(any("总预算 45 对" in item.value for item in app.caption))
        next(n for n in app.number_input if n.label == "最多编译方案").set_value(1).run()
        self.assertTrue(any("45 对" in item.value for item in app.info))
        next(n for n in app.number_input if n.label == "最多编译方案").set_value(2)
        next(t for t in app.text_input if t.label == "配对预算").set_value("45").run()
        self.assertFalse(app.exception)
        self.assertFalse(any("45 对" in item.value for item in app.info))

    def test_offline_source_cases_show_opposite_recommendations(self):
        labels = {entry: label for label, (entry, _) in SOURCE_DEMOS.items()}
        for entry, label in labels.items():
            conclusion, widget = ("推荐补丁", "success")
            if entry == "normalized_blend":
                conclusion, widget = "保留原实现", "warning"
            elif entry == "chain":
                conclusion = "推荐 Inductor 执行"
            with self.subTest(label=label):
                app = AppTest.from_file(str(REPO / "src/kernelagent/workbench/app.py"), default_timeout=30)
                app.query_params["page"] = "source"
                app.run()
                app.radio[0].set_value(label).run()
                app.button(key="source_archive").click().run()
                self.assertFalse(app.exception)
                self.assertFalse(app.error)
                self.assertIn(conclusion, [item.value for item in getattr(app, widget)])
                self.assertTrue(any("归档核验通过" in item.value for item in app.success))
                if entry in SOURCE_CALIBRATIONS:
                    self.assertIn("已发布的独立计时复测", [item.label for item in app.expander])
                next(button for button in app.button if button.label == "准备源码证据包").click().run()
                self.assertFalse(app.exception)
                self.assertIn("下载源码证据 ZIP", [item.label for item in app.get("download_button")])

    def test_offline_demo_shows_decode_decision_and_budget_error(self):
        app = AppTest.from_file(str(REPO / "src/kernelagent/workbench/app.py"), default_timeout=30)
        app.query_params["page"] = "new"
        app.run()
        self.assertFalse(app.exception)
        app.number_input[0].set_value(11).run()
        self.assertIn("总预算至少需要 12 对", app.error[0].value)
        app.button(key="demo_nav").click().run()
        self.assertFalse(app.exception)
        self.assertIn("核验", app.success[0].value)
        self.assertIn("证据不足以替换", [item.value.strip("*") for item in app.markdown])
