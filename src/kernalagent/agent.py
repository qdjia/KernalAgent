import re
from pathlib import Path
from uuid import uuid4

from .experiment import BUILTIN_IMPLEMENTATIONS, ExperimentConfig, save_result, validate_implementation
from .operators import REGISTRY
from .workflow import bench, write_report


NEGATED_PROFILE = re.compile(
    r"\b(?:do\s+not|don['’]t|no|without|skip|disable)\s+(?:nsight\s+)?"
    r"(?:profil(?:e|ing)|profiler|nsight|captur(?:e|ing)|collect(?:ing)?)\b|"
    r"(?:不要|不需要|无需|禁止|跳过|不)\s*(?:采集|抓取|启用|使用)\s*(?:nsight|profiler|性能追踪)",
    re.IGNORECASE,
)


def requested_pair(text: str) -> dict[str, str]:
    roles = {}
    for key, label in (("baseline", r"baseline|基线"), ("candidate", r"candidate|候选")):
        identifier = r"[`\"']?([a-z](?:[a-z0-9_.-]*[a-z0-9])?)[`\"']?"
        role = rf"(?:{label})(?:\s+(?:id|implementation)\b|实现)?"
        before = re.search(rf"{role}\s*(?:[:=：]|\bis\b|为|用)?\s*{identifier}", text)
        after = re.search(rf"{identifier}\s*(?:as\s+(?:the\s+)?|(?:作为|为)\s*){role}", text)
        if match := after or before:
            roles[key] = match.group(1)
    pair = re.search(r"\b([a-z][a-z0-9_.-]*)\s+(?:vs\.?|versus)\s+([a-z][a-z0-9_.-]*)\b", text)
    if pair:
        roles = {"baseline": pair.group(1), "candidate": pair.group(2), **roles}
    return roles


def parse_request(
    request: str, *, baseline: str | None = None, candidate: str | None = None, profile: bool | None = None
) -> dict:
    text = request.lower()
    model = bool(re.search(r"resnet[\s-]*18", text))
    matches = [name for name, operator in REGISTRY.items() if re.search(operator.aliases, text)]
    if len(matches) > 1 or (model and matches and matches != ["softmax"]):
        raise ValueError("specify one operator per request. ResNet-18 supplies logits for Softmax")
    if matches == ["attention"]:
        raise ValueError("Attention requires captured Q/K/V. Use `attention capture`, `attention plan` and `task start`.")
    if not matches and not model:
        raise ValueError("name an operator (Softmax, Matmul or LayerNorm) or request the ResNet-18 workload")

    dtypes = set(re.findall(r"(?<![a-z0-9_])(?:bfloat|bf|float|fp|int)\d+(?![a-z0-9_])", text))
    aliases = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}
    dtypes = {aliases.get(dtype, dtype) for dtype in dtypes}
    if len(dtypes) > 1:
        raise ValueError("specify one dtype per request")

    shapes = re.findall(r"\[\s*(\d+(?:\s*[,，]\s*\d+)*)\s*\]|(\d+(?:\s*[x×]\s*\d+)+)", text)
    if len(shapes) > 1 or (model and shapes):
        raise ValueError("specify one shape for a synthetic run. The ResNet-18 workload supplies its own shape")
    if not model and not shapes:
        raise ValueError("specify an input shape such as [4096, 2048] or 4096x2048")
    shape = [int(value) for value in re.findall(r"\d+", "".join(shapes[0]))] if shapes else [1, 1000]
    config = {"shape": shape, "dtype": next(iter(dtypes), "float32")}
    for field, label, default in (
        ("warmup", r"预热|warm\s*up", 20),
        ("samples", r"采样|samples?", 50),
        ("seed", r"种子|seed", 42),
    ):
        match = re.search(rf"(?:{label})\s*[:：=]?\s*(-?\d+)", text)
        if match is None:
            match = re.search(rf"(-?\d+)\s*(?:次\s*)?(?:{label})(?!\s*[:：=]?\s*\d)", text)
        config[field] = int(match.group(1)) if match else default
    operator = matches[0] if matches else "softmax"
    ExperimentConfig.parse(config, operator)
    selected = requested_pair(text)
    baseline = baseline or selected.get("baseline", "torch_builtin")
    candidate = candidate or selected.get("candidate", "nvrtc_fused" if operator == "softmax" else "torch_eager")
    for implementation in (baseline, candidate):
        validate_implementation(operator, implementation)
    if baseline == candidate:
        raise ValueError("baseline and candidate must be distinct implementation IDs")
    if profile is None:
        profile = not NEGATED_PROFILE.search(text) and bool(
            re.search(r"(?:采集|抓取|capture|collect|enable)\s*(?:the\s+)?(?:nsight|profiler)|\bprofil(?:e|ing)\b", text)
        )
    return {
        "action": "run",
        "workload": "resnet18" if model else None,
        "baseline": baseline,
        "candidate": candidate,
        "profile": profile,
        "config": {"operator": operator, **config},
    }


def run_agent(
    request: str,
    output: Path | None,
    results: tuple[Path, Path] | None,
    profiles: tuple[Path, Path] | None,
    image: Path | None,
    cache: Path,
    *, baseline: str | None = None, candidate: str | None = None, profile: bool | None = None,
) -> Path:
    output = output or (Path("results") / f"agent-{uuid4().hex[:10]}")
    if profiles and not results:
        raise ValueError("--profiles requires the corresponding --results")
    history = re.search(r"已有|历史|读取|离线|existing|historical|import", request, re.IGNORECASE)
    if history and not results:
        raise ValueError("provide both historical result paths with --results")
    if results:
        from .compare import comparable_runs

        if image:
            raise ValueError("--image is only used for a new ResNet-18 workload")
        left, right = comparable_runs(*results)
        if (baseline and baseline != left.implementation) or (candidate and candidate != right.implementation):
            raise ValueError("requested implementation IDs differ from the historical results")
        if profile:
            raise ValueError("--profile requires a new experiment; use --profiles for historical traces")
        output.mkdir(parents=True, exist_ok=False)
        save_result(output / "plan.json", {
            "request": request,
            "action": "analyze_profiles" if profiles else "compare_results",
            "results": [str(path.resolve()) for path in results],
            "profiles": [str(path.resolve()) for path in profiles] if profiles else [],
            "baseline": left.implementation,
            "candidate": right.implementation,
            "profile": False,
        })
        report = output / "report.md"
        write_report(*results, report, profiles=profiles)
        return report

    plan = parse_request(request, baseline=baseline, candidate=candidate, profile=profile)
    if image and not plan["workload"]:
        raise ValueError("--image requires the ResNet-18 workload")
    softmax = plan["config"]["operator"] == "softmax"
    if plan["profile"] and not softmax:
        from .profiler import collect, find_nsys

        find_nsys()
    output.mkdir(parents=True, exist_ok=False)
    config = dict(plan["config"])
    if plan["workload"]:
        from .model import capture_logits

        config["shape"] = capture_logits(output / "logits.json", cache, image)
        config["input_file"] = "logits.json"
    config_path = output / "config.json"
    save_result(config_path, config)
    if softmax:
        from .rounds import run_experiment

        additional = [name for name in BUILTIN_IMPLEMENTATIONS if name != plan["baseline"]] if plan["candidate"] == "nvrtc_fused" else []
        return run_experiment({
            "request": request, "baseline": plan["baseline"], "candidate": plan["candidate"],
            "profile": plan["profile"], "also_compare": additional,
            "scenarios": [{"name": "resnet18" if plan["workload"] else "softmax", "config": config_path.name}],
        }, output, output / "experiment")

    save_result(output / "plan.json", {"request": request, **plan})
    baseline, candidate = output / "baseline.json", output / "candidate.json"
    for implementation, result in zip((plan["baseline"], plan["candidate"]), (baseline, candidate)):
        bench(config_path, implementation, result)

    report = output / "report.md"
    write_report(baseline, candidate, report, config=config_path)
    if plan["profile"]:
        left = collect(config_path, plan["baseline"], output / "profile-baseline")
        right = collect(config_path, plan["candidate"], output / "profile-candidate")
        write_report(baseline, candidate, report, profiles=(left, right), config=config_path)
    return report
