import os
import re
from pathlib import Path
from statistics import median

from .compare import comparable_runs
from .experiment import IMPLEMENTATIONS, ExperimentConfig, load_case, load_object, save_result


def bench(
    config: Path, implementation: str, output: Path, *, block_size: int = 1, pair_execution: dict | None = None
) -> dict:
    experiment, recorded = load_case(config, config_sha256=pair_execution["config_sha256"] if pair_execution else None)
    if pair_execution and (recorded["sha256"] if recorded else None) != pair_execution["input_sha256"]:
        raise ValueError(f"{config}: input_sha256 differs from the pair spec")
    inputs = [config]
    if recorded:
        inputs.append(recorded["source_path"])
    if any(output.resolve() == path.resolve() or (output.exists() and output.samefile(path)) for path in inputs):
        raise ValueError("output must be a different file from the experiment configuration and recorded input")
    try:
        from .benchmark import run_benchmark
    except ModuleNotFoundError as error:
        if error.name == "torch":
            raise RuntimeError("PyTorch is required for bench. Use `uv run --extra cuda kernalagent bench`.") from error
        raise
    result = run_benchmark(experiment, implementation, recorded, block_size=block_size)
    if pair_execution:
        result["pair_execution"] = pair_execution
    save_result(output, result)
    if not result["correctness"]["passed"]:
        raise RuntimeError(f"correctness check failed. See {output} for details.")
    print(f"Saved {len(result['latencies_ms'])} CUDA latency samples to {output}")
    return result


def run_suite(path: Path, output: Path) -> None:
    suite = load_object(path)
    if set(suite) != {"operator", "baseline", "candidate", "cases"}:
        raise ValueError("suite requires operator, baseline, candidate and cases")
    if suite["operator"] == "attention":
        raise ValueError("Attention suites require captured Q/K/V. Use `attention plan` and `experiment` or `task start`.")
    baseline, candidate = suite["baseline"], suite["candidate"]
    if baseline not in IMPLEMENTATIONS or candidate not in IMPLEMENTATIONS:
        raise ValueError("suite baseline and candidate must name supported implementations")
    if not isinstance(suite["cases"], list) or not suite["cases"]:
        raise ValueError("suite cases must be a nonempty array")

    cases = {}
    for case in suite["cases"]:
        if not isinstance(case, dict) or not isinstance(case.get("name"), str):
            raise ValueError("each suite case requires a name and a benchmark configuration")
        name = case["name"]
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name) or name in cases:
            raise ValueError(f"invalid or duplicate case name: {name}")
        config = {key: value for key, value in case.items() if key != "name"}
        ExperimentConfig.parse(config, suite["operator"])
        cases[name] = {"operator": suite["operator"], **config}

    output.mkdir(parents=True, exist_ok=False)
    lines = ["# Suite results", "", "| Case | Shape | Baseline (ms) | Candidate (ms) | Speedup |", "|---|---|---:|---:|---:|"]
    for name, config in cases.items():
        directory = output / name
        config_path = directory / "config.json"
        baseline_path, candidate_path = directory / "baseline.json", directory / "candidate.json"
        save_result(config_path, config)
        bench(config_path, baseline, baseline_path)
        bench(config_path, candidate, candidate_path)
        left, right = comparable_runs(baseline_path, candidate_path)
        base, cand = median(left.latencies_ms), median(right.latencies_ms)
        lines.append(f"| [{name}]({name}/report.md) | {config['shape']} | {base:.6f} | {cand:.6f} | {base/cand:.4f}x |")
        write_report(baseline_path, candidate_path, directory / "report.md", config=config_path)
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def link(path: Path, report: Path) -> str:
    try:
        return Path(os.path.relpath(path.resolve(), report.parent.resolve())).as_posix()
    except ValueError:
        return path.resolve().as_uri()


def read_profile(path: Path, result_path: Path) -> dict:
    timeline = load_object(path)
    if not all(isinstance(timeline.get(key), str) for key in ("run", "trace_range", "trace")):
        raise ValueError(f"{path}: missing trace or profiled result information")
    profile_run = path.parent / timeline["run"]
    comparable_runs(result_path, profile_run)
    original, profiled = load_object(result_path), load_object(profile_run)
    if (
        timeline["trace_range"] != profiled.get("trace_range")
        or original["implementation"] != profiled["implementation"]
    ):
        raise ValueError(f"{path}: profile and result refer to different runs")
    if not isinstance(timeline.get("kernel_summary"), list) or not timeline["kernel_summary"]:
        raise ValueError(f"{path}: missing CUDA kernel summary")
    return {**timeline, "trace": path.parent / timeline["trace"]}


def write_report(
    left_path: Path,
    right_path: Path,
    output: Path,
    *,
    profiles: tuple[Path, Path] | None = None,
    config: Path | None = None,
) -> None:
    baseline, candidate = comparable_runs(left_path, right_path)
    base, cand = median(baseline.latencies_ms), median(candidate.latencies_ms)
    conditions = baseline.conditions
    inputs = conditions["config"]
    protected = [left_path, right_path, *(profiles or ())]
    if config:
        protected.append(config)
        expected = ExperimentConfig.parse(inputs, conditions["operator"])
        configured, recorded = load_case(config)
        fingerprint = recorded["sha256"] if recorded else None
        if configured != expected or fingerprint != conditions.get("input_sha256"):
            raise ValueError(f"{config}: configuration differs from the benchmark results")
        if recorded:
            protected.append(recorded["source_path"])
    if any(
        output.resolve() == path.resolve() or (output.exists() and path.exists() and output.samefile(path))
        for path in protected
    ):
        raise ValueError("report output must be a different file from its inputs")

    runtime = conditions["runtime"]
    lines = [
        f"# {conditions['operator']} 性能报告", "",
        f"GPU 为 {conditions['device']['name']}。输入形状 `{inputs['shape']}`，dtype 为 `{inputs['dtype']}`。",
        f"运行环境为 `{runtime['os']}`、PyTorch `{runtime['pytorch']}` 和 CUDA `{runtime['cuda']}`。",
        "", "| 实现 | 中位延迟 (ms) | 样本数 |", "|---|---:|---:|",
        f"| [{baseline.implementation}](<{link(left_path, output)}>) | {base:.6f} | {len(baseline.latencies_ms)} |",
        f"| [{candidate.implementation}](<{link(right_path, output)}>) | {cand:.6f} | {len(candidate.latencies_ms)} |",
        "", f"候选加速比（基线 / 候选）为 **{base / cand:.4f}×**。两份结果均通过正确性检查。",
    ]
    if workload := conditions.get("workload"):
        if conditions["operator"] == "attention":
            lines += ["", f"输入为 `{workload['model']}` 第 {workload['layer']} 层的 `{workload['stage']}` SDPA 调用。"
                           "延迟只覆盖该算子。"]
        else:
            lines += ["", f"输入来自 `{workload['model']}` 对实际图像的推理。"]
        lines.append(f"记录文件的 SHA-256 为 `{conditions['input_sha256']}`。")
        if "top1" in workload and "model_input_shape" in workload:
            lines.append(f"模型输入形状为 `{workload['model_input_shape']}`，首选类别为 `{workload['top1']}`。")
    if config:
        lines += ["", f"使用同一份[实验配置](<{link(config, output)}>)重跑。"]

    if profiles:
        timelines = [read_profile(path, result) for path, result in zip(profiles, (left_path, right_path))]
        lines += ["", "## Nsight Systems 证据", ""]
        metrics = []
        for label, path, timeline in zip(("基线", "候选"), profiles, timelines):
            kernels = timeline["kernel_summary"]
            calls = sum(row["calls"] for row in kernels)
            total = sum(row["total_ns"] for row in kernels) / 1e6
            metrics.append((calls, total))
            lines.append(
                f"- {label}有 {calls} 次 CUDA kernel 调用，累计 {total:.6f} ms，"
                f"累计耗时最高的 kernel 为 `{kernels[0]['name']}`。"
                f"采样区间内有 {len(timeline['cpu_cuda_api'])} 条 CPU CUDA API 事件。"
                f"[CPU/GPU 时间线](<{link(path, output)}>) "
                f"[原始 Profiler 记录](<{link(Path(timeline['trace']), output)}>)"
            )
        difference = metrics[1][1] - metrics[0][1]
        call_difference = metrics[1][0] - metrics[0][0]
        samples = inputs["samples"] * conditions.get("calls_per_sample", 1)
        lines += [
            "", f"按每次算子调用折算，候选的 GPU kernel 时间比基线相差 {difference / samples:+.6f} ms，"
            f"kernel 调用数相差 {call_difference / samples:+g} 次。以上差值来自追踪运行。",
        ]
        if metrics[1][0] > metrics[0][0]:
            next_run = "下一轮固定输入、dtype 和采样参数，只更换候选实现，测试合并 GPU kernel 后调用次数和中位延迟的变化。"
        else:
            next_run = "下一轮固定实现、dtype 和采样参数，只改变输入形状最后一维，观察延迟和主要 kernel 耗时的变化。"
    elif conditions["operator"] == "attention":
        next_run = "使用已探测成功的后端和同一套 Q/K/V 做 A/A 与交替 A/B，检查差值是否超过复测波动。"
    else:
        next_run = "下一轮固定输入、dtype 和采样参数，补采两种实现的 CUDA kernel 和 CPU 提交时间线，定位延迟差距。"
    lines += ["", next_run]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
