"""Run the same checkpointed task graph with labeled, deterministic pair and model fixtures."""

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from statistics import mean
from time import perf_counter

from kernelagent import REPO
from kernelagent.agent.decision import CallJournal, DecisionContext, call_metrics, decide, recommendations
from kernelagent.benchmarking.experiment import BLOCK_TIMING_METHOD, TIMING_METHOD, load_object, save_result, save_text
from kernelagent.agent.model_api import MODES, ModelReply, model_settings
from kernelagent.benchmarking.pair import check_output_path, measure_pair, read_completed_pair
from kernelagent.benchmarking.rounds import evaluate, initial_pairs, read_saved_plan, summarize_scenario
from kernelagent.agent.task import TaskRunner, backend_context, decision_actions, summarize_assessments

BASELINE = "torch_builtin"
RUN_ID = "e" * 32
EXAMPLES = REPO / "examples"


def load_cases():
    return load_object(EXAMPLES / "decision-cases.json")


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
            result = {"action_id": "unknown/pair" if self.case == "illegal_action" else action["action_id"],
                      **action["claims"][0]}
            if self.case == "invalid_reference":
                result["fact_ids"] = ["unknown/fact"]
        else:
            requested = self.case == "review_redirect" and "resnet18" in by_scene
            action = by_scene["resnet18"] if requested else next(item for item in choices
                                                                 if item["action_id"] == payload["proposed_action"])
            result = {"verdict": "request_more_evidence" if requested else "accept", "action_id": action["action_id"],
                      **action["claims"][0]}
        return ModelReply(json.dumps(result), {})


def fixture_delta(label, scene, number):
    deltas = label.get("deltas", ((1, 5, 8), (1, 5, 8)))
    return deltas[int(scene == "resnet18")][number - 1] / 1000


def fixture_runner(case: str, root: Path, *, crash=False) -> TaskRunner:
    root = root.resolve()
    label = load_cases()["fixtures"][case]

    def run(spec, output, **kwargs):
        case_config = spec.validate()
        operator = case_config.pop("operator")

        def bench(config, implementation, path, *, block_size, pair_execution):
            # The event intervals are deterministic fixtures, including on the crash replay.
            with (root / "benchmarks.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps([spec.pair_id, pair_execution["slot"], implementation]) + "\n")
            value = 0.010 + 0.002 * (pair_execution["slot"] - 1) if spec.phase == "aa" else (
                0.012 if implementation == BASELINE else 0.012 - fixture_delta(label, spec.scenario, spec.round_number)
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
    corpus = load_cases()
    settings = model_settings(mode, "https://fixture.invalid/v1", "fixture-planner", "fixture-reviewer", timeout=1)
    runner = fixture_runner(case, root, crash=crash)
    return runner.start(plan, corpus["goal"], 12 + corpus["fixtures"][case]["extra"], run_id=RUN_ID, settings=settings)


def replay_case(case: str, mode: str, root: Path, plan: Path) -> dict:
    label = load_cases()["fixtures"][case]
    if case == "interrupted":
        command = [sys.executable, "-m", "kernelagent.studies.evaluation", case, mode, str(root), str(plan)]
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
        assert label["extra"] and primary in ("synthetic", "resnet18")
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
    injected = {"api_timeout": "timeout", "illegal_action": "invalid_output", "invalid_reference": "invalid_facts"}
    if mode != "rules" and case in injected:
        assert metrics["fallbacks"].get(injected[case]) == 1
    valid_evidence = {pair["completion"] for pair in pairs}
    cited, false_speedups = 0, 0
    for scene, group in summary["task"]["recommendations"].items():
        for conclusion in group.values():
            cited += bool(conclusion["evidence"]) and set(conclusion["evidence"]) <= valid_evidence
            count = len(next(item for item in summary["scenarios"] if item["name"] == scene)["ab"][BASELINE])
            numeric = evaluate([fixture_delta(label, scene, number) for number in range(1, count + 1)], 0.004)
            false_speedups += conclusion["verdict"] == "候选更快" and numeric != "候选更快"
    return {"case": case, "mode": mode, "expected": label["expected"], "label": label["label"], "selected": primary,
            "action_matches": int(primary in label["expected"]), "legal_action": 1, "cited_conclusions": cited,
            "false_speedups": false_speedups, "duplicate_benchmarks": duplicate_benchmarks,
            "duplicate_pairs": duplicate_pairs, "duplicate_budget": double_budget,
            "budget": summary["task"]["budget"], "resumed_pair": pending, **metrics,
            "report": f"{root.parent.name}/{root.name}/{RUN_ID}/report.md"}


def evaluate_modes(output: Path) -> Path:
    output = output.resolve()
    corpus = load_cases()
    check_output_path(output / "m0" / "c0" / RUN_ID / "synthetic/aa/torch_builtin/1/attempts/000001/2-torch_builtin.json")
    output.mkdir(parents=True, exist_ok=False)
    plan = EXAMPLES / "softmax-portfolio.json"
    results = [replay_case(case, mode, output / f"m{m}" / f"c{i}", plan)
               for m, mode in enumerate(MODES) for i, case in enumerate(corpus["fixtures"])]
    return export_comparison(output, results, {"model": "test_double", "measurements": "test_fixture"}, corpus,
                             "脚本化模型和计时样本。CUDA 执行次数为零，进程重启计入端到端耗时。")


def frozen_cases(output: Path, source: Path, settings: dict) -> Path:
    """Run every mode on the same verified initial CUDA pairs, without submitting work."""
    from kernelagent.agent.model_api import ChatBackend

    output, source = output.resolve(), source.resolve()
    plan, digest = read_saved_plan(source / "plan.json")
    measurements = [summarize_scenario(plan, scenario, [(spec, read_completed_pair(spec, source))
                                                        for spec in initial_pairs(plan, scenario)])
                    for scenario in plan["scenarios"]]
    evidence = TaskRunner.evidence_index(measurements, source)
    assessments = summarize_assessments(measurements, plan["candidate"])
    backends = backend_context(plan)
    corpus = load_object(EXAMPLES / "attention-decisions.json") if backends else load_cases()
    modes = ("rules", "adaptive") if backends else MODES
    check_output_path(output / "evaluation.sqlite3")
    output.mkdir(parents=True, exist_ok=False)
    results = []
    for mode in modes:
        for case, label in corpus["frozen"].items():
            start = perf_counter()
            remaining = label["remaining"]
            allowed = decision_actions(plan, source, assessments, list(evidence), remaining)
            requested = label.get("requested_backend")
            expected = label["expected"]
            if requested:
                if not all(requested in item["unavailable"] for item in backends.values()):
                    raise ValueError(f"{case}: the frozen probe must show {requested} unavailable in both stages")
                allowed = [{**allowed[-1], "parameters": {"stop_reason": "unsupported_candidate"},
                            "rationale": f"{requested} did not pass the input-specific backend probe."}]
            if case == "decode_priority" and not any(item["parameters"].get("scenario") == "decode" for item in allowed):
                expected = ["finish"]
            goal = label.get("goal", corpus["goal"])
            context = DecisionContext(goal, remaining, assessments, tuple(allowed), evidence, backends)
            journal = CallJournal(output / "evaluation.sqlite3", f"{mode}:{case}")
            action, audit = decide(context, {**settings, "mode": mode}, ChatBackend(), journal, 1)
            selected = action["parameters"].get("scenario", "finish")
            conclusions = recommendations(assessments, evidence, list(assessments) if requested else audit["withheld"], backends)
            false_speedups = sum(row["verdict"] == "候选更快" and assessments[scene][baseline]["verdict"] != "候选更快"
                                 for scene, group in conclusions.items() for baseline, row in group.items())
            cited = sum(bool(row["evidence"]) and set(row["evidence"]) <= set(evidence)
                        for group in conclusions.values() for row in group.values())
            row = {"case": case, "mode": mode, "expected": expected, "label": label["label"], "goal": goal,
                   "selected": selected, "action_matches": int(selected in expected), "legal_action": 1,
                   "false_speedups": false_speedups, "cited_conclusions": cited,
                   "extra_pairs": 0, "proposed_pairs": int(action["kind"] == "benchmark_pair"),
                   "timed_gpu_ms": 0, "duplicate_benchmarks": 0, "duplicate_pairs": 0, "duplicate_budget": 0,
                   "remaining_budget": remaining, **call_metrics(audit["calls"]),
                   "roles": {role: call_metrics([c for c in audit["calls"] if c["role"] == role])
                             for role in ("planner", "reviewer")}, "wall_ms": (perf_counter() - start) * 1000,
                   "action": action, "audit": audit, "conclusions": conclusions,
                   **({"backends": backends, "legal_actions": [item["action_id"] for item in allowed]} if backends else {})}
            results.append(row)
    return export_comparison(output, results, {"model": "real_api", "measurements": "frozen_cuda",
                                               "run_id": plan["run_id"], "plan_sha256": digest,
                                               "planner_model": settings["planner_model"],
                                               "reviewer_model": settings["reviewer_model"]}, corpus,
                             "真实模型读取同一批已验证的 CUDA 产物。仅执行决策，补测建议未提交 GPU。")


def export_comparison(output, results, sources, corpus, description):
    lines = ["# 决策策略评估", "", description, "",
             "| 模式 | 合法／任务 | 命中／任务 | 误报加速 | 有证据结论 | 无效引用 | 调用 | token | 额外配对（建议） | 模型 ms | 端到端 ms/任务 | 重复配对／扣减 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    totals = {}
    for mode in MODES:
        group = [row for row in results if row["mode"] == mode]
        if not group:
            continue
        total = {key: sum(row[key] for row in group) for key in (
            "legal_action", "action_matches", "false_speedups", "cited_conclusions", "model_calls", "extra_pairs",
            "model_ms", "timed_gpu_ms", "duplicate_benchmarks", "duplicate_pairs", "duplicate_budget",
        )}
        total["wall_mean_ms"] = mean(row["wall_ms"] for row in group)
        total["tasks"] = len(group)
        total["proposed_pairs"] = sum(row.get("proposed_pairs", row["extra_pairs"]) for row in group)
        total["tokens"] = sum(row["tokens"].get("total_tokens", 0) for row in group)
        for error in ("timeout", "invalid_output", "invalid_facts"):
            total[error] = sum(row["fallbacks"].get(error, 0) for row in group)
        totals[mode] = total
        n = len(group)
        lines.append(f"| `{mode}` | {total['legal_action']}/{n} | {total['action_matches']}/{n} | {total['false_speedups']} | "
                     f"{total['cited_conclusions']} | {total['invalid_facts']} | {total['model_calls']} | {total['tokens']} | "
                     f"{total['extra_pairs']}（{total['proposed_pairs']}） | {total['model_ms']:.2f} | {total['wall_mean_ms']:.2f} | "
                     f"{total['duplicate_pairs']}/{total['duplicate_budget']} |")
    lines.extend(["", "## 未命中与回退用例", ""])
    for row in results:
        if not row["action_matches"] or row["fallbacks"]:
            link = f" [运行报告]({row['report']})" if "report" in row else ""
            lines.append(f"- `{row['mode']}` 的 `{row['case']}` 选择 `{row['selected']}`，预期集合为 `{row['expected']}`，"
                         f"回退记录为 `{row['fallbacks']}`。{link}")
    lines.extend(["", "[完整 JSON 及逐用例记录](evaluation.json)"])
    save_result(output / "evaluation.json", {"sources": sources, "corpus_version": corpus["version"],
                "goal": corpus["goal"], "totals": totals, "cases": results})
    report = output / "report.md"
    save_text(report, "\n".join(lines) + "\n")
    return report


if __name__ == "__main__":
    case, mode, root, plan = sys.argv[1:]
    start_case(case, mode, Path(root), Path(plan), crash=True)
