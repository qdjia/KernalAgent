"""Run the same checkpointed task graph with labeled, deterministic pair and model fixtures."""

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

from .decision import INCONCLUSIVE, CallJournal
from .experiment import BLOCK_TIMING_METHOD, TIMING_METHOD, load_object, save_result, save_text
from .model_api import MODES, ModelReply, model_settings
from .pair import measure_pair
from .rounds import evaluate
from .task import TaskRunner

BASELINE = "torch_builtin"
GOAL = "Prioritize latency for deployed ResNet-18 logits if just one extra pair can be run."
RUN_ID = "e" * 32
CASES = {
    "sufficient": {"deltas": ((8, 9), (8, 9)), "expected": ("finish",), "extra": 1},
    "near_noise": {"expected": ("resnet18", "finish"), "extra": 1},
    "conflict": {"deltas": ((8, 9), (-8, -9)), "expected": ("finish",), "extra": 1},
    "review_redirect": {"expected": ("resnet18",), "extra": 1},
    "budget_exhausted": {"expected": ("finish",), "extra": 0},
    "illegal_action": {"expected": ("synthetic",), "extra": 1},
    "api_timeout": {"expected": ("synthetic",), "extra": 1},
    "interrupted": {"expected": ("synthetic", "resnet18"), "extra": 1},
}


class FixtureBackend:
    source = "test_double"

    def __init__(self, case):
        self.case = case

    def complete(self, role, settings, prompt, payload):
        choices = payload["legal_actions"]
        by_scene = {action.get("scenario"): action for action in choices}
        if role == "planner":
            if self.case == "api_timeout":
                raise TimeoutError
            scene = "synthetic" if self.case == "review_redirect" else "resnet18"
            action = by_scene.get(scene) or choices[-1]
            evidence = [ref for ref, item in payload["evidence"].items() if item["scenario"] == scene]
            result = {"action_id": "unknown/pair" if self.case == "illegal_action" else action["action_id"],
                      "rationale": "fixture proposal for the target scenario", "evidence": evidence[:2]}
        else:
            scene = "synthetic" if self.case == "conflict" else "resnet18"
            requested = self.case == "review_redirect" and scene in by_scene
            result = {
                "verdict": "request_more_evidence" if requested else ("insufficient_evidence" if self.case == "conflict" else "accept"),
                "scenario": scene, "rationale": "fixture review of the selected evidence",
                "evidence": [ref for ref, item in payload["evidence"].items() if item["scenario"] == scene][:2],
                "action_id": by_scene[scene]["action_id"] if requested else None,
            }
        return ModelReply(json.dumps(result), {})


def fixture_delta(case, scene, number):
    deltas = CASES[case].get("deltas", ((1, 5, 8), (1, 5, 8)))
    return deltas[int(scene == "resnet18")][number - 1] / 1000


def fixture_runner(case: str, root: Path, *, crash=False) -> TaskRunner:
    root = root.resolve()

    def run(spec, output, **kwargs):
        case_config = spec.validate()
        operator = case_config.pop("operator")

        def bench(config, implementation, path, *, block_size, pair_execution):
            # The event intervals are deterministic fixtures, including on the crash replay.
            with (root / "benchmarks.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps([spec.pair_id, pair_execution["slot"], implementation]) + "\n")
            value = 0.010 + 0.002 * (pair_execution["slot"] - 1) if spec.phase == "aa" else (
                0.012 if implementation == BASELINE else 0.012 - fixture_delta(case, spec.scenario, spec.round_number)
            )
            conditions = {
                "operator": operator, "axis": -1, "config": case_config, "input_generation": "test_fixture",
                "input_sha256": spec.input_sha256, "accumulation_dtype": "float32",
                "timing_method": BLOCK_TIMING_METHOD if block_size > 1 else TIMING_METHOD,
                "device": {"name": "Offline fixture", "compute_capability": [0, 0], "total_memory_bytes": 0, "driver_version": None},
                "runtime": {"pytorch": "fixture", "cuda": None, "python": sys.version.split()[0], "os": "fixture"},
                "verification": {"reference": BASELINE, "rtol": 0, "atol": 0},
            }
            if block_size > 1:
                conditions["calls_per_sample"] = block_size
                value = (value * block_size) / block_size
            raw = {"schema_version": 1, "implementation": implementation, "source": "test_fixture", "conditions": conditions,
                   "correctness": {"passed": True}, "latencies_ms": [value] * case_config["samples"], "pair_execution": pair_execution}
            if block_size > 1:
                raw["block_elapsed_ms"] = [value * block_size] * case_config["samples"]
            save_result(path, raw)
            return raw

        result = measure_pair(spec, output, benchmark=bench, **kwargs)
        if crash and spec.phase == "ab" and spec.round_number == 3:
            os._exit(91)
        return result

    return TaskRunner(root, source="test_fixture", pair_runner=run, backend=FixtureBackend(case),
                      gpu_lock=root.parent / "fixture-gpu.lock")


def start_case(case, mode, root, plan, *, crash=False):
    settings = model_settings(mode, "https://fixture.invalid/v1", "fixture-planner", "fixture-reviewer", timeout=1)
    runner = fixture_runner(case, root, crash=crash)
    return runner.start(plan, GOAL, 12 + CASES[case]["extra"], run_id=RUN_ID, settings=settings)


def replay_case(case: str, mode: str, root: Path, plan: Path) -> dict:
    if case == "interrupted":
        command = [sys.executable, "-m", "kernalagent.evaluation", case, mode, str(root), str(plan)]
        completed = subprocess.run(command, timeout=90)
        if completed.returncode != 91:
            raise RuntimeError(f"replay worker did not exit at the commit boundary ({completed.returncode})")
        runner = fixture_runner(case, root)
        before = runner.status(RUN_ID)
        assert before["completed_pairs"] == 12 and before["pending_action"]["kind"] == "benchmark_pair"
        pending = before["pending_action"]["action_id"]
        calls_before = CallJournal(root / "checkpoints.sqlite3", RUN_ID).records()
        runner.resume(RUN_ID)
        calls_after = CallJournal(root / "checkpoints.sqlite3", RUN_ID).records()
        assert all(call in calls_after for call in calls_before)
    else:
        start_case(case, mode, root, plan)
        pending = None

    output = root / RUN_ID
    summary = load_object(output / "summary.json")
    journal = load_object(output / "decisions.json")
    actions = journal["decisions"]
    selected = actions[12]
    primary = selected["parameters"].get("scenario", "finish")
    pairs = [pair for scene in summary["scenarios"] for phase in ("aa", "ab") for group in scene[phase].values() for pair in group]
    executed = [json.loads(line) for line in (root / "benchmarks.jsonl").read_text().splitlines()]
    benchmarks = {action["action_id"]: action for action in actions if action["kind"] == "benchmark_pair"}
    expected = []
    for scene in ("synthetic", "resnet18"):
        block_size = 1 if scene == "synthetic" else 64
        for phase, comparisons in (("aa", (BASELINE, "nvrtc_fused")), ("ab", (BASELINE,))):
            for number in (1, 2):
                for comparison in comparisons:
                    pair_id = f"{RUN_ID}/{scene}/{phase}/{comparison}/{number}"
                    order = [comparison, comparison] if phase == "aa" else [BASELINE, "nvrtc_fused"][::1 if number % 2 else -1]
                    action = benchmarks[pair_id]
                    assert action["parameters"]["order"] == order and action["parameters"]["block_size"] == block_size
                    expected.extend([[pair_id, i, name] for i, name in enumerate(order, 1)])
    if selected["kind"] == "benchmark_pair":
        spec = selected["parameters"]
        assert CASES[case]["extra"] and primary in ("synthetic", "resnet18")
        assert spec["round_number"] == 3 and spec["phase"] == "ab" and spec["comparison"] == BASELINE
        assert spec["order"] == [BASELINE, "nvrtc_fused"] and spec["block_size"] == (1 if primary == "synthetic" else 64)
        expected.extend([[selected["action_id"], i, name] for i, name in enumerate(spec["order"], 1)])
    duplicate_benchmarks = len(executed) - len({tuple(run) for run in executed})
    duplicate_pairs = len({call[0] for call, count in Counter(map(tuple, executed)).items() if count > 1})
    assert executed == expected, (case, mode, executed)
    assert len(pairs) == len(benchmarks) == len({pair["pair_id"] for pair in pairs})
    assert summary["task"]["used_budget"] <= summary["task"]["budget"]
    if pending:
        assert [pair["disposition"] for pair in pairs if pair["pair_id"] == pending] == ["reused"]
    metrics = summary["task"]["metrics"]
    double_budget = summary["task"]["used_budget"] - len(pairs)
    assert double_budget == 0
    if mode != "rules" and case in {"api_timeout", "illegal_action"}:
        assert metrics["fallbacks"].get("timeout" if case == "api_timeout" else "invalid_output") == 1
    valid_evidence = {pair["completion"] for pair in pairs}
    cited, false_speedups = 0, 0
    for scene, group in summary["task"]["recommendations"].items():
        for conclusion in group.values():
            cited += bool(conclusion["evidence"]) and set(conclusion["evidence"]) <= valid_evidence
            count = len(next(item for item in summary["scenarios"] if item["name"] == scene)["ab"][BASELINE])
            numeric = evaluate([fixture_delta(case, scene, number) for number in range(1, count + 1)], 0.004)
            false_speedups += conclusion["verdict"] == "候选更快" and numeric != "候选更快"
    return {"case": case, "mode": mode, "expected": list(CASES[case]["expected"]), "selected": primary,
            "action_matches": int(primary in CASES[case]["expected"]), "legal_action": 1, "cited_conclusions": cited,
            "false_speedups": false_speedups, "duplicate_benchmarks": duplicate_benchmarks,
            "duplicate_pairs": duplicate_pairs, "duplicate_budget": double_budget,
            "budget": summary["task"]["budget"], "resumed_pair": pending, **metrics,
            "report": f"{mode}/{case}/{RUN_ID}/report.md"}


def evaluate_modes(output: Path) -> Path:
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    plan = Path("examples/softmax-portfolio.json").resolve()
    results = [replay_case(case, mode, output / mode / case, plan) for mode in MODES for case in CASES]
    lines = ["# 双 Agent 离线回放", "", "同一批用例和配对预算。模型为 `fixture-planner` 和 `fixture-reviewer` 测试替身。"
             "事件时间来自合成计时样本，CUDA 执行次数为零。耗时列中的进程重启耗时计入端到端。", "",
             "| 模式 | 合法 | 符合预期 | 误报加速 | 有证据结论 | 模型调用/任务 | 额外配对 | 模型耗时 ms | 回放事件 ms | 端到端 ms/任务 | 超时/非法回退 | 重复配对/扣减 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    totals = {}
    for mode in MODES:
        group = [row for row in results if row["mode"] == mode]
        total = {key: sum(row[key] for row in group) for key in (
            "legal_action", "action_matches", "false_speedups", "cited_conclusions", "model_calls", "extra_pairs",
            "model_ms", "timed_gpu_ms", "duplicate_benchmarks", "duplicate_pairs", "duplicate_budget",
        )}
        total["wall_mean_ms"] = mean(row["wall_ms"] for row in group)
        for error in ("timeout", "invalid_output"):
            total[error] = sum(row["fallbacks"].get(error, 0) for row in group)
        totals[mode] = total
        lines.append(f"| `{mode}` | {total['legal_action']} | {total['action_matches']} | {total['false_speedups']} | "
                     f"{total['cited_conclusions']} | {total['model_calls']/len(group):.2f} | {total['extra_pairs']} | "
                     f"{total['model_ms']:.2f} | {total['timed_gpu_ms']:.2f} | {total['wall_mean_ms']:.2f} | "
                     f"{total['timeout']}/{total['invalid_output']} | {total['duplicate_pairs']}/{total['duplicate_budget']} |")
    lines.extend(["", "## 未命中与回退用例", ""])
    for row in results:
        if not row["action_matches"] or row["fallbacks"]:
            lines.append(f"- `{row['mode']}` 的 `{row['case']}` 选择 `{row['selected']}`，预期集合为 `{row['expected']}`，"
                         f"回退记录为 `{row['fallbacks']}`。 [运行报告]({row['report']})")
    lines.extend(["", "[完整 JSON 及逐用例记录](evaluation.json)"])
    save_result(output / "evaluation.json", {"sources": {"model": "test_double", "measurements": "test_fixture"},
                "totals": totals, "cases": results})
    report = output / "report.md"
    save_text(report, "\n".join(lines) + "\n")
    return report


if __name__ == "__main__":
    case, mode, root, plan = sys.argv[1:]
    start_case(case, mode, Path(root), Path(plan), crash=True)
