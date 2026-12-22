import hashlib
import os
import re
from collections.abc import Sequence
from pathlib import Path
from statistics import median
from uuid import uuid4

from kernelagent.benchmarking.compare import check_conditions
from kernelagent.capture.attention_input import BACKENDS, DEFAULT, deployment_choice
from kernelagent.benchmarking.experiment import load_case, load_object, save_result, save_text, validate_block_size, validate_implementation
from kernelagent.benchmarking.quality import qualify
from kernelagent.benchmarking.pair import PairSpec, execution_lock, fingerprint, measure_pair
from kernelagent.benchmarking.workflow import bench, link, read_profile

NOISE_MULTIPLIER = 2


def load_plan(path: Path, **overrides) -> dict:
    plan = load_object(path)
    plan.pop("run_id", None)
    plan.pop("plan_sha256", None)
    plan.update({key: value for key, value in overrides.items() if value is not None})
    if overrides.get("candidate") is not None and isinstance(plan.get("scenarios"), list):
        plan["scenarios"] = [{key: value for key, value in scene.items() if key != "candidate"}
                             if isinstance(scene, dict) else scene for scene in plan["scenarios"]]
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
            "name", "config", "block_size", "profile", "config_sha256", "input_sha256", "candidate", "backend_probe",
        }:
            raise ValueError("invalid scenario in the experiment plan")
        name, config_path = scenario.get("name"), scenario.get("config")
        if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name) or name in names:
            raise ValueError(f"invalid or duplicate scenario name: {name!r}")
        if not isinstance(config_path, str) or not config_path:
            raise ValueError(f"{name}: config must be a benchmark configuration path")
        path = (origin / config_path).resolve()
        config_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if "config_sha256" in scenario and scenario["config_sha256"] != config_sha:
            raise ValueError(
                f"{name}: config_sha256 differs for {path}. Saved {scenario['config_sha256']}, current {config_sha}"
            )
        config, recorded = load_case(path, config_sha256=config_sha)
        candidate = candidate_for(plan, scenario)
        implementations = [plan["baseline"], *additional, candidate]
        for implementation in implementations:
            validate_implementation(config.operator, implementation)
        if len(set(implementations)) != len(implementations):
            raise ValueError(f"{name}: baseline, candidate and also_compare must contain distinct implementation IDs")
        input_sha = recorded["sha256"] if recorded else None
        if "input_sha256" in scenario and scenario["input_sha256"] != input_sha:
            source = recorded["source_path"] if recorded else path
            raise ValueError(
                f"{name}: input_sha256 differs for {source}. Saved {scenario['input_sha256']}, current {input_sha}"
            )
        block_size = scenario.get("block_size", 1)
        validate_block_size(block_size)
        profile = scenario.get("profile", True)
        if type(profile) is not bool:
            raise ValueError(f"{name}: scenario profile must be true or false")
        probe = scenario.get("backend_probe")
        if config.operator == "attention":
            validate_attention_probe(name, probe, input_sha, implementations)
        elif probe is not None:
            raise ValueError(f"{name}: backend_probe is specific to attention")
        scenarios.append({
            "name": name, "config": path, "block_size": block_size, "profile": profile,
            "config_sha256": config_sha, "input_sha256": input_sha,
            **{key: scenario[key] for key in ("candidate", "backend_probe") if key in scenario},
        })
        names.add(name)
    return {**plan, "rounds": rounds, "also_compare": additional, "scenarios": scenarios}


def candidate_for(plan, scenario):
    return scenario.get("candidate", plan["candidate"])


def validate_attention_probe(scene, probe, input_sha, implementations):
    if not isinstance(probe, dict) or probe.get("input_sha256") != input_sha or not isinstance(probe.get("backends"), dict):
        raise ValueError(f"{scene}: Attention requires a backend probe for its current input; run `kernelagent attention plan`")
    for name in implementations:
        item = probe["backends"].get(name)
        if (not isinstance(item, dict) or item.get("supported") is not True or item.get("actual_backend") not in BACKENDS
            or (name != DEFAULT and item["actual_backend"] != name)):
            reason = item.get("reason", "dispatch is unverified") if isinstance(item, dict) else "backend was not probed"
            raise ValueError(f"{scene}: {name} is unavailable: {reason}")


def evaluate(deltas: list[float], noise: float) -> str:
    typical = median(deltas)
    if typical > noise and all(delta > 0 for delta in deltas):
        return "候选更快"
    if typical < -noise and all(delta < 0 for delta in deltas):
        return "候选更慢"
    return "当前数据不足以确认收益"


def make_pair_spec(plan: dict, scenario: dict, phase: str, comparison: str, number: int) -> PairSpec:
    order = (comparison, comparison) if phase == "aa" else (comparison, candidate_for(plan, scenario))
    if phase == "ab" and number % 2 == 0:
        order = (order[1], order[0])
    return PairSpec(
        plan["run_id"], scenario["name"], phase, comparison, number, scenario["config"],
        scenario["config_sha256"], scenario["input_sha256"], order, scenario["block_size"],
    )


def initial_pairs(plan: dict, scenario: dict):
    baselines = (plan["baseline"], *plan["also_compare"])
    for phase, comparisons in (("aa", (*baselines, candidate_for(plan, scenario))), ("ab", baselines)):
        for number in range(1, plan["rounds"] + 1):
            for comparison in comparisons:
                yield make_pair_spec(plan, scenario, phase, comparison, number)


def run_scenario(plan: dict, scenario: dict, output: Path) -> dict:
    conditions = None
    pairs = []
    for spec in initial_pairs(plan, scenario):
        pair = measure_pair(spec, output.parent, benchmark=bench, expected_conditions=conditions)
        conditions = pair["conditions"]
        pairs.append((spec, pair))
    return summarize_scenario(plan, scenario, pairs)


def summarize_scenario(plan: dict, scenario: dict, pairs: list[tuple[PairSpec, dict]]) -> dict:
    config, _ = load_case(scenario["config"], config_sha256=scenario["config_sha256"])
    baselines = (plan["baseline"], *plan["also_compare"])
    candidate = candidate_for(plan, scenario)
    aa = {name: [] for name in (*baselines, candidate)}
    ab = {name: [] for name in baselines}
    conditions = pairs[0][1]["conditions"]
    probe = scenario.get("backend_probe")
    if probe:
        device = {"device": conditions["device"]["name"], "driver": conditions["device"]["driver_version"],
                  **{key: conditions["runtime"][key] for key in ("pytorch", "cuda", "cudnn")}}
        if any(probe.get(key) != value for key, value in device.items()):
            raise ValueError(f"{scenario['name']}: SDPA probe and measurements used different runtime conditions; rerun the probe")
    for spec, measured in pairs:
        check_conditions(conditions, measured["conditions"])
        pair = {**measured}
        if probe:
            for run in pair["runs"]:
                observed = run["initialization"]["actual_backend"]
                if observed != probe["backends"][run["implementation"]]["actual_backend"]:
                    raise ValueError(f"{scenario['name']}: {run['implementation']} now uses {observed}; rerun the SDPA probe")
        if spec.phase == "aa":
            pair["delta_ms"] = pair["runs"][0]["median_ms"] - pair["runs"][1]["median_ms"]
            aa[spec.comparison].append(pair)
        else:
            base, cand = (
                pair["runs"][spec.order.index(implementation)]["median_ms"]
                for implementation in (spec.comparison, candidate)
            )
            pair["delta_ms"] = base - cand
            pair["speedup"] = base / cand
            ab[spec.comparison].append(pair)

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
        series = [*aa[name], *aa[candidate], *pairs]
        if all("samples_ms" in run for pair in series for run in pair["runs"]):
            ordered = [{"id": pair["pair_id"], "phase": "aa" if pair["order"][0] == pair["order"][1] else "ab",
                        "order": pair["order"], "samples_ms": [run["samples_ms"] for run in pair["runs"]]} for pair in series]
            comparisons[name] = qualify(comparisons[name], ordered)
    return {
        "name": scenario["name"], "shape": list(config.shape), "dtype": config.dtype, "samples": config.samples,
        "config": scenario["config"], "aa": aa, "ab": ab, "noise_ms": noise, "comparisons": comparisons,
        "profile": {}, "conditions": conditions,
        **({"candidate": candidate, "backend_probe": scenario["backend_probe"]} if "backend_probe" in scenario else {}),
    }


def capture_scenario(plan: dict, scenario: dict, measured: dict, output: Path) -> None:
    from kernelagent.benchmarking.profiler import collect

    baseline, candidate = plan["baseline"], candidate_for(plan, scenario)
    pair = measured["ab"][baseline][0]
    for name, run in zip(pair["order"], pair["runs"]):
        profiles = output / "profiles"
        directory = profiles / name
        retry = 1
        while directory.exists():
            try:
                saved = read_capture(directory, scenario, name, run["file"])
            except (OSError, ValueError):
                directory = profiles / f"{name}-retry-{retry}"
                retry += 1
            else:
                measured["profile"][name] = saved
                break
        else:
            details = directory / "capture.json"
            try:
                collect(scenario["config"], name, directory, block_size=scenario["block_size"])
                measured["profile"][name] = read_capture(directory, scenario, name, run["file"])
            except (OSError, RuntimeError, ValueError) as error:
                measured["profile"][name] = {
                    "status": "pending_acceptance", "error": str(error),
                    **({"details": details} if details.is_file() else {}),
                }


def read_capture(directory: Path, scenario: dict, name: str, raw_result: Path) -> dict:
    details = directory / "capture.json"
    metadata = load_object(details)
    if metadata.get("config_sha256") != scenario["config_sha256"] or metadata.get("implementation") != name:
        raise ValueError(f"{details}: capture differs from the saved plan")
    if metadata.get("status") == "pending_acceptance" and isinstance(metadata.get("error"), str):
        diagnostics = metadata.get("diagnostics")
        if not isinstance(diagnostics, list) or not all(isinstance(line, str) for line in diagnostics):
            raise ValueError(f"{details}: invalid capture diagnostics")
        return {
            "status": "pending_acceptance", "details": details,
            "error": "; ".join(diagnostics[:4]) or metadata["error"],
        }
    timeline, sqlite = directory / "timeline.json", directory / "timeline.sqlite"
    if metadata.get("status") != "captured" or not sqlite.is_file() or not (directory / "capture.nsys-rep").is_file():
        raise ValueError(f"{details}: incomplete capture")
    profile = read_profile(timeline, raw_result)
    return {
        "status": "captured", "details": details, "timeline": timeline, "trace": profile["trace"],
        "sqlite": sqlite, "version": metadata.get("nsight_version"), "kernels": profile["kernel_summary"],
    }


def write_experiment_report(plan: dict, scenarios: list[dict], destination: Path, *, intro: Sequence[str] = ()) -> None:
    operators = {item["conditions"]["operator"] for item in scenarios}
    title = "Softmax 多轮实验" if operators == {"softmax"} else "SDPA Attention 配对实验" if operators == {"attention"} else "算子配对实验"
    lines = [
        f"# {title}", "", "[执行计划](plan.json) · [结构化汇总](summary.json)", "",
        *intro,
        f"主基线 `{plan['baseline']}`，默认候选 `{plan['candidate']}`，初始每组 {plan['rounds']} 轮。",
        f"计划中的 Nsight 开关为 `{'true' if plan['profile'] else 'false'}`。延迟判断使用独立的无追踪运行。",
        f"阈值取基线和候选各自 A/A 轮内中位延迟差绝对值最大值的 {NOISE_MULTIPLIER} 倍。",
        "只有 A/B 各轮方向一致，且配对差值的中位数绝对值超过阈值时，才判断更快或更慢。",
    ]
    for scene in scenarios:
        sample = next(iter(scene["aa"].values()))[0]
        candidate = candidate_for(plan, scene)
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
                f"| `{name}` / `{candidate}` | {result['median_speedup']:.4f}× | "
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
                        f"| `{name}` | [{index}](<{link(pair['completion'], destination)}>) | {order} | "
                        f"[{first['median_ms'] * 1000:.3f}](<{link(first['file'], destination)}>) | "
                        f"[{second['median_ms'] * 1000:.3f}](<{link(second['file'], destination)}>) | "
                        f"{pair['delta_ms'] * 1000:+.3f} |"
                    )
            lines.append("")
        for name, row in scene["comparisons"].items():
            if "quality" in row:
                lines.append(f"测量质量 · {name} · {row['quality']['status']}")
        first = scene["aa"][candidate][0]["runs"][0]["initialization"]
        if "nvrtc_version" in first:
            lines += [
                f"候选初始化使用 NVRTC `{first['nvrtc_version']}`，目标 `{first['architecture']}`。"
                f"编译 {first['compile_ms']:.3f} ms，加载模块 {first['module_init_ms']:.3f} ms，"
                f"首调及同步 {first['first_call_ms']:.3f} ms。稳态采样前执行正确性检查和预热。", "",
            ]
        if "backend_probe" in scene:
            lines.extend(attention_report_lines(scene, plan["baseline"], candidate))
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
                left, right = (scene["profile"][name]["kernels"] for name in (plan["baseline"], candidate))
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
    save_text(destination, "\n".join(lines) + "\n")


def attention_report_lines(scene, baseline, candidate):
    conditions = scene["conditions"]
    workload, layouts = conditions["workload"], conditions["tensor_layout"]
    probe = scene["backend_probe"]["backends"]
    lines = ["### SDPA 后端证据", "",
             f"`{workload['model']}`，revision `{workload['revision']}`，第 {workload['layer']} 层。"
             f"模型 Q/KV 头数 {workload['model_query_heads']}/{workload['model_kv_heads']}，"
             f"实际 SDPA 头数 {layouts['q']['shape'][1]}/{layouts['k']['shape'][1]}。",
             f"Q/KV 长度 {layouts['q']['shape'][-2]}/{layouts['k']['shape'][-2]}，"
             f"左 padding {workload['attention_mask'].count(0)}，参数 `{conditions['sdpa']}`。",
             f"GPU 显存 {conditions['device']['total_memory_bytes']} B，cuDNN `{conditions['runtime']['cudnn']}`，"
             f"每次运行预热 {conditions['config']['warmup']} 次。原始输入 SHA-256 `{conditions['input_sha256']}`。",
             "计时范围为稳态 SDPA 算子调用。KV cache 构造、模型前向其他算子和恢复输入 layout 在计时区间之外。", "",
             "| 请求后端 | 探测与实际 ATen 路径 |", "|---|---|"]
    for name, row in probe.items():
        operators = ", ".join(row.get("aten_dispatch_ops", []))
        if row["supported"]:
            detail = f"`{row['actual_backend']}` · `{operators}`"
        else:
            errors = [row["reason"], *row["warnings"]]
            for check in ("math_check", "capture_check"):
                if check in row and not row[check]["passed"]:
                    errors.append(f"{check} 最大绝对误差 {row[check]['max_abs_error']}")
            detail = "；".join(errors).replace("\n", " ").replace("|", "\\|")
        lines.append(f"| `{name}` | {detail} |")
    lines.append("")
    for name in (baseline, candidate):
        details = scene["aa"][name][0]["runs"][0]["initialization"]
        lines.append(f"`{name}` 首轮算子峰值显存增量为 {details['peak_increment_bytes']} B，"
                     f"计时前输入恢复和 layout 准备耗时 {details['input_layout_setup_ms']:.3f} ms。")
    verdict = scene["comparisons"][baseline]["verdict"]
    choice = deployment_choice(baseline, candidate, {name: row["actual_backend"] for name, row in probe.items()
                                                     if row["supported"]}, verdict)["deployment_reason"]
    if choice == "same_dispatch":
        recommendation = f"保留 `{baseline}`，两种请求实际使用同一后端。"
    elif choice == "supported_speedup":
        recommendation = f"当前输入和环境下，推荐 `{candidate}`。"
    elif choice == "candidate_slower":
        recommendation = f"保留 `{baseline}`，候选在配对实测中更慢。"
    else:
        recommendation = "继续使用默认策略，当前配对证据不足以确认替换收益。"
    return [*lines, "", recommendation, ""]


def run_experiment(raw: dict, origin: Path, output: Path) -> Path:
    plan = validate_plan(raw, origin)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    with execution_lock(output / "experiment.lock"):
        plan["run_id"] = uuid4().hex
        save_plan(plan, output)
        return execute_experiment(plan, output)


def save_plan(plan: dict, output: Path) -> None:
    scenarios = []
    for scenario in plan["scenarios"]:
        try:
            path = os.path.relpath(scenario["config"], output)
        except ValueError:
            path = str(scenario["config"])
        scenarios.append({**scenario, "config": Path(path).as_posix()})
    document = {**plan, "scenarios": scenarios}
    save_result(output / "plan.json", {**document, "plan_sha256": fingerprint(document)})


def resume_experiment(output: Path) -> Path:
    output = output.resolve()
    plan_path = output / "plan.json"
    if not plan_path.is_file():
        raise ValueError(f"{output}: no saved plan.json. Start a new experiment")
    with execution_lock(output / "experiment.lock"):
        plan, _ = read_saved_plan(plan_path)
        if plan["run_id"] is None:
            # Older plans can be resumed, but their flat result files have no attempt identity.
            plan["run_id"] = uuid4().hex
            save_plan(plan, output)
        return execute_experiment(plan, output)


def read_saved_plan(path: Path) -> tuple[dict, str | None]:
    try:
        saved = load_object(path)
        sealed = "run_id" in saved or "plan_sha256" in saved
        run_id = saved.pop("run_id", None)
        digest = saved.pop("plan_sha256", None)
        if sealed and (
            not isinstance(run_id, str) or not re.fullmatch(r"[0-9a-f]{32}", run_id)
            or digest != fingerprint({**saved, "run_id": run_id})
        ):
            raise ValueError(f"{path}: saved plan fingerprint differs")
        plan = validate_plan(saved, path.parent)
        for scenario in saved["scenarios"]:
            if "config_sha256" not in scenario or "input_sha256" not in scenario:
                raise ValueError(f"{scenario['name']}: saved plan is missing config or input fingerprints")
    except (OSError, ValueError) as error:
        raise ValueError(f"{error}. Start in a new run directory") from error
    return {**plan, "run_id": run_id}, digest


def execute_experiment(plan: dict, output: Path) -> Path:
    measurements = [run_scenario(plan, scenario, output / scenario["name"]) for scenario in plan["scenarios"]]
    for scenario, measured in zip(plan["scenarios"], measurements):
        if plan["profile"] and scenario["profile"]:
            capture_scenario(plan, scenario, measured, output / scenario["name"])

    return write_experiment_outputs(plan, measurements, output)


def write_experiment_outputs(
    plan: dict, measurements: list[dict], output: Path, *, intro: Sequence[str] = (), extra: dict | None = None
) -> Path:
    # Keep result references portable relative to the summary next to the saved plan.
    def portable(value):
        if isinstance(value, Path):
            return link(value, output / "summary.json")
        if isinstance(value, dict):
            return {key: portable(item) for key, item in value.items()}
        if isinstance(value, list):
            return [portable(item) for item in value]
        return value

    save_result(output / "summary.json", {
        "run_id": plan["run_id"], "plan": "plan.json", "scenarios": portable(measurements), **(extra or {}),
    })
    report = output / "report.md"
    write_experiment_report(plan, measurements, report, intro=intro)
    return report
