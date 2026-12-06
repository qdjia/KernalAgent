import hashlib
import os
import re
from pathlib import Path
from statistics import median

from .compare import comparable_runs, read_run
from .experiment import load_case, load_object, save_result, validate_block_size, validate_implementation
from .workflow import bench, link, read_profile

NOISE_MULTIPLIER = 2


def load_plan(path: Path, **overrides) -> dict:
    plan = {**load_object(path), **{key: value for key, value in overrides.items() if value is not None}}
    additional = plan.get("also_compare")
    if overrides.get("also_compare") is None and isinstance(additional, list):
        chosen = tuple(overrides[key] for key in ("baseline", "candidate") if overrides.get(key) is not None)
        plan["also_compare"] = [name for name in additional if name not in chosen]
    return plan


def validate_plan(plan: dict, origin: Path) -> dict:
    allowed = {"baseline", "candidate", "also_compare", "profile", "rounds", "scenarios", "request"}
    if plan.keys() - allowed or {"baseline", "candidate", "profile", "scenarios"} - plan.keys():
        raise ValueError("plan requires baseline, candidate, profile and scenarios")
    additional = plan.get("also_compare", [])
    if not isinstance(additional, list):
        raise ValueError("also_compare must be an array of baseline IDs")
    implementations = [plan["baseline"], *additional, plan["candidate"]]
    for implementation in implementations:
        validate_implementation("softmax", implementation)
    if len(set(implementations)) != len(implementations):
        raise ValueError("baseline, candidate and also_compare must contain distinct implementation IDs")
    rounds = plan.get("rounds", 4)
    if type(rounds) is not int or rounds < 2:
        raise ValueError("rounds must be an integer >= 2")
    if type(plan["profile"]) is not bool:
        raise ValueError("profile must be true or false")
    if not isinstance(plan["scenarios"], list) or not plan["scenarios"]:
        raise ValueError("scenarios must be a nonempty array")

    names = set()
    scenarios = []
    for scenario in plan["scenarios"]:
        if not isinstance(scenario, dict) or scenario.keys() - {
            "name", "config", "block_size", "profile", "config_sha256", "input_sha256",
        }:
            raise ValueError("invalid scenario in the experiment plan")
        name, config_path = scenario.get("name"), scenario.get("config")
        if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name) or name in names:
            raise ValueError(f"invalid or duplicate scenario name: {name!r}")
        if not isinstance(config_path, str) or not config_path:
            raise ValueError(f"{name}: config must be a benchmark configuration path")
        path = (origin / config_path).resolve()
        config, recorded = load_case(path)
        if config.operator != "softmax":
            raise ValueError(f"{name}: experiment requires a Softmax configuration")
        config_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        input_sha = recorded["sha256"] if recorded else None
        for key, digest in (("config_sha256", config_sha), ("input_sha256", input_sha)):
            if key in scenario and scenario[key] != digest:
                raise ValueError(f"{name}: {key} differs from the saved plan")
        block_size = scenario.get("block_size", 1)
        validate_block_size(block_size)
        profile = scenario.get("profile", True)
        if type(profile) is not bool:
            raise ValueError(f"{name}: scenario profile must be true or false")
        scenarios.append({
            "name": name, "config": path, "block_size": block_size, "profile": profile,
            "config_sha256": config_sha, "input_sha256": input_sha,
        })
        names.add(name)
    return {**plan, "rounds": rounds, "also_compare": additional, "scenarios": scenarios}


def evaluate(deltas: list[float], noise: float) -> str:
    typical = median(deltas)
    if typical > noise and all(delta > 0 for delta in deltas):
        return "候选更快"
    if typical < -noise and all(delta < 0 for delta in deltas):
        return "候选更慢"
    return "当前数据不足以确认收益"


def measure_pair(config: Path, block: int, directory: Path, order: tuple[str, str]) -> dict:
    paths = [directory / f"{index}-{name}.json" for index, name in enumerate(order, start=1)]
    results = [bench(config, name, path, block_size=block) for name, path in zip(order, paths)]
    runs = comparable_runs(*paths)
    return {
        "order": list(order),
        "timing_method": runs[0].conditions["timing_method"],
        "calls_per_sample": block,
        "runs": [
            {
                "file": path,
                "median_ms": median(run.latencies_ms),
                "correctness": result["correctness"],
                "initialization": result["implementation_details"],
            }
            for path, run, result in zip(paths, runs, results)
        ],
    }


def run_scenario(plan: dict, scenario: dict, output: Path) -> dict:
    config, _ = load_case(scenario["config"])
    baselines = (plan["baseline"], *plan["also_compare"])
    candidate = plan["candidate"]
    block = scenario["block_size"]
    aa = {name: [] for name in (*baselines, candidate)}
    ab = {name: [] for name in baselines}
    for index in range(1, plan["rounds"] + 1):
        for name, pairs in aa.items():
            pair = measure_pair(scenario["config"], block, output / "aa" / name / str(index), (name, name))
            pair["delta_ms"] = pair["runs"][0]["median_ms"] - pair["runs"][1]["median_ms"]
            pairs.append(pair)
    for index in range(1, plan["rounds"] + 1):
        for name, pairs in ab.items():
            order = (name, candidate) if index % 2 else (candidate, name)
            pair = measure_pair(scenario["config"], block, output / "ab" / name / str(index), order)
            base, cand = (pair["runs"][order.index(implementation)]["median_ms"] for implementation in (name, candidate))
            pair["delta_ms"] = base - cand
            pair["speedup"] = base / cand
            pairs.append(pair)

    anchor = aa[plan["baseline"]][0]["runs"][0]["file"]
    for comparisons in (aa, ab):
        for pairs in comparisons.values():
            for pair in pairs:
                comparable_runs(anchor, pair["runs"][0]["file"])

    noise = {name: max(abs(pair["delta_ms"]) for pair in pairs) for name, pairs in aa.items()}
    comparisons = {}
    for name, pairs in ab.items():
        deltas = [pair["delta_ms"] for pair in pairs]
        threshold = NOISE_MULTIPLIER * max(noise[name], noise[candidate])
        comparisons[name] = {
            "threshold_ms": threshold,
            "median_delta_ms": median(deltas),
            "min_delta_ms": min(deltas),
            "max_delta_ms": max(deltas),
            "median_speedup": median(pair["speedup"] for pair in pairs),
            "verdict": evaluate(deltas, threshold),
        }
    return {
        "name": scenario["name"], "shape": list(config.shape), "dtype": config.dtype, "samples": config.samples,
        "config": scenario["config"], "aa": aa, "ab": ab, "noise_ms": noise, "comparisons": comparisons,
        "profile": {}, "conditions": read_run(anchor).conditions,
    }


def capture_scenario(plan: dict, scenario: dict, measured: dict, output: Path) -> None:
    from .profiler import collect

    baseline, candidate = plan["baseline"], plan["candidate"]
    pair = measured["ab"][baseline][0]
    for name, run in zip(pair["order"], pair["runs"]):
        directory = output / "profiles" / name
        details = directory / "capture.json"
        try:
            timeline = collect(scenario["config"], name, directory, block_size=scenario["block_size"])
            profile = read_profile(timeline, run["file"])
            metadata = load_object(details)
            measured["profile"][name] = {
                "status": "captured", "details": details, "timeline": timeline, "trace": profile["trace"],
                "sqlite": directory / metadata["sqlite"], "version": metadata["nsight_version"],
                "kernels": profile["kernel_summary"],
            }
        except (OSError, RuntimeError, ValueError) as error:
            measured["profile"][name] = {
                "status": "pending_acceptance", "error": str(error),
                **({"details": details} if details.is_file() else {}),
            }


def write_experiment_report(plan: dict, scenarios: list[dict], destination: Path) -> None:
    lines = [
        "# Softmax 多轮实验", "", "[执行计划](plan.json) · [结构化汇总](summary.json)", "",
        f"主基线 `{plan['baseline']}`，候选 `{plan['candidate']}`，每组 {plan['rounds']} 轮。",
        f"计划中的 Nsight 开关为 `{'true' if plan['profile'] else 'false'}`。延迟判断使用独立的无追踪运行。",
        f"阈值取基线和候选各自 A/A 轮内中位延迟差绝对值最大值的 {NOISE_MULTIPLIER} 倍。",
        "只有 A/B 各轮方向一致，且配对差值的中位数绝对值超过阈值时，才判断更快或更慢。",
    ]
    for scene in scenarios:
        sample = next(iter(scene["aa"].values()))[0]
        source = link(scene["config"], destination)
        conditions = scene["conditions"]
        runtime = conditions["runtime"]
        lines += [
            "", f"## {scene['name']}", "",
            f"形状 `{scene['shape']}`，`{scene['dtype']}`，每次运行 {scene['samples']} 个样本，"
            f"每个样本 {sample['calls_per_sample']} 次调用。计时方式 `{sample['timing_method']}`。"
            f"[输入配置](<{source}>)",
            f"GPU 为 {conditions['device']['name']}，驱动 `{conditions['device']['driver_version']}`。"
            f"运行环境为 `{runtime['os']}`、PyTorch `{runtime['pytorch']}` 和 CUDA `{runtime['cuda']}`。",
            "", "| 比较 | 加速比中位数 | 配对差中位数 (µs) | 轮间配对差范围 (µs) | A/A 阈值 (µs) | 判定 |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for name, result in scene["comparisons"].items():
            lines.append(
                f"| `{name}` / `{plan['candidate']}` | {result['median_speedup']:.4f}× | "
                f"{result['median_delta_ms'] * 1000:+.3f} | [{result['min_delta_ms'] * 1000:+.3f}, "
                f"{result['max_delta_ms'] * 1000:+.3f}] | {result['threshold_ms'] * 1000:.3f} | {result['verdict']} |"
            )
        noise = "、".join(f"`{name}` {value * 1000:.3f} µs" for name, value in scene["noise_ms"].items())
        lines += [
            "", f"各实现的 A/A 最大绝对差为 {noise}。",
            "A/A 差为第一次减第二次。A/B 差为基线减候选。下表中的所有运行均通过正确性校验。", "",
        ]
        for phase in ("aa", "ab"):
            lines += [
                f"### {phase.upper()[0]}/{phase.upper()[1]}", "",
                "| 对照组 | 轮 | 实际顺序 | 第一次中位数 (µs) | 第二次中位数 (µs) | 配对差 (µs) |",
                "|---|---:|---|---:|---:|---:|",
            ]
            for name, pairs in scene[phase].items():
                for index, pair in enumerate(pairs, start=1):
                    first, second = pair["runs"]
                    order = " → ".join(f"`{implementation}`" for implementation in pair["order"])
                    lines.append(
                        f"| `{name}` | {index} | {order} | "
                        f"[{first['median_ms'] * 1000:.3f}](<{link(first['file'], destination)}>) | "
                        f"[{second['median_ms'] * 1000:.3f}](<{link(second['file'], destination)}>) | "
                        f"{pair['delta_ms'] * 1000:+.3f} |"
                    )
            lines.append("")
        first = scene["aa"][plan["candidate"]][0]["runs"][0]["initialization"]
        if "nvrtc_version" in first:
            lines += [
                f"候选初始化使用 NVRTC `{first['nvrtc_version']}`，目标 `{first['architecture']}`。"
                f"编译 {first['compile_ms']:.3f} ms，加载模块 {first['module_init_ms']:.3f} ms，"
                f"首调及同步 {first['first_call_ms']:.3f} ms。稳态采样前执行正确性检查和预热。", "",
            ]
        if scene["profile"]:
            lines.extend(["### Nsight Systems", ""])
            for name, profile in scene["profile"].items():
                if profile["status"] == "captured":
                    kernels = profile["kernels"]
                    calls = sum(kernel["calls"] for kernel in kernels)
                    total = sum(kernel["total_ns"] for kernel in kernels) / 1e6
                    lines.append(
                        f"- `{name}` 有 {calls} 次 kernel 调用，累计 {total:.6f} ms，主要 kernel 为 "
                        f"`{kernels[0]['name']}`。 [时间线](<{link(profile['timeline'], destination)}>) "
                        f"[原始记录](<{link(profile['trace'], destination)}>) "
                        f"[SQLite](<{link(profile['sqlite'], destination)}>) "
                        f"[采集配置和版本](<{link(profile['details'], destination)}>)"
                    )
                else:
                    error = profile["error"].replace("\n", " ")
                    details = f" [失败命令和日志信息](<{link(profile['details'], destination)}>)" if "details" in profile else ""
                    lines.append(f"- `{name}` 原生采集待验收。{error}。{details}")
            if all(profile["status"] == "captured" for profile in scene["profile"].values()):
                left, right = (scene["profile"][name]["kernels"] for name in (plan["baseline"], plan["candidate"]))
                call_delta = sum(row["calls"] for row in right) - sum(row["calls"] for row in left)
                device_delta = (sum(row["total_ns"] for row in right) - sum(row["total_ns"] for row in left)) / 1e6
                calls_measured = scene["samples"] * sample["calls_per_sample"]
                lines += [
                    "", f"按每次算子调用折算，候选的 kernel 数量差为 {call_delta / calls_measured:+g}，"
                    f"设备侧累计 kernel 时间差为 {device_delta * 1000 / calls_measured:+.3f} µs。"
                    "调用数的变化用于验证融合，kernel 时间差用于解释设备侧耗时。",
                ]
        else:
            lines.append("该场景未采集 Nsight。")
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_experiment(raw: dict, origin: Path, output: Path) -> Path:
    plan = validate_plan(raw, origin)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    plan_path = output / "plan.json"
    scenarios = []
    for scenario in plan["scenarios"]:
        try:
            path = os.path.relpath(scenario["config"], output)
        except ValueError:
            path = str(scenario["config"])
        scenarios.append({**scenario, "config": path})
    save_result(plan_path, {**plan, "scenarios": scenarios})
    measurements = [run_scenario(plan, scenario, output / scenario["name"]) for scenario in plan["scenarios"]]
    for scenario, measured in zip(plan["scenarios"], measurements):
        if plan["profile"] and scenario["profile"]:
            capture_scenario(plan, scenario, measured, output / scenario["name"])

    # Keep result references portable relative to the summary next to the saved plan.
    def portable(value):
        if isinstance(value, Path):
            return link(value, plan_path)
        if isinstance(value, dict):
            return {key: portable(item) for key, item in value.items()}
        if isinstance(value, list):
            return [portable(item) for item in value]
        return value

    save_result(output / "summary.json", {"plan": plan_path.name, "scenarios": portable(measurements)})
    report = output / "report.md"
    write_experiment_report(plan, measurements, report)
    return report
