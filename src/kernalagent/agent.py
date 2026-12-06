import re
from pathlib import Path
from uuid import uuid4

from .experiment import IMPLEMENTATIONS, ExperimentConfig, save_result
from .operators import REGISTRY
from .workflow import bench, write_report


def parse_request(request: str) -> dict:
    text = request.lower()
    model = bool(re.search(r"resnet[\s-]*18", text))
    matches = [name for name, operator in REGISTRY.items() if re.search(operator.aliases, text)]
    if len(matches) > 1 or (model and matches and matches != ["softmax"]):
        raise ValueError("specify one operator per request. ResNet-18 supplies logits for Softmax")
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
    return {
        "action": "run",
        "workload": "resnet18" if model else None,
        "profile": bool(re.search(r"(?:采集|抓取).*?(?:nsight|profiler)|\bprofile\b", text)),
        "config": {"operator": operator, **config},
    }


def run_agent(
    request: str,
    output: Path | None,
    results: tuple[Path, Path] | None,
    profiles: tuple[Path, Path] | None,
    image: Path | None,
    cache: Path,
) -> Path:
    output = output or (Path("results") / f"agent-{uuid4().hex[:10]}")
    if profiles and not results:
        raise ValueError("--profiles requires the corresponding --results")
    history = re.search(r"已有|历史|读取|离线|existing|historical|import", request, re.IGNORECASE)
    if history and not results:
        raise ValueError("provide both historical result paths with --results")
    if results:
        if image:
            raise ValueError("--image is only used for a new ResNet-18 workload")
        output.mkdir(parents=True, exist_ok=False)
        save_result(output / "plan.json", {
            "request": request,
            "action": "analyze_profiles" if profiles else "compare_results",
            "results": [str(path.resolve()) for path in results],
            "profiles": [str(path.resolve()) for path in profiles] if profiles else [],
        })
        report = output / "report.md"
        write_report(*results, report, profiles=profiles)
        return report

    plan = parse_request(request)
    if image and not plan["workload"]:
        raise ValueError("--image requires the ResNet-18 workload")
    if plan["profile"]:
        from .profiler import collect, find_nsys

        find_nsys()
    output.mkdir(parents=True, exist_ok=False)
    save_result(output / "plan.json", {"request": request, **plan})
    config = dict(plan["config"])
    if plan["workload"]:
        from .model import capture_logits

        config["shape"] = capture_logits(output / "logits.json", cache, image)
        config["input_file"] = "logits.json"
    config_path = output / "config.json"
    save_result(config_path, config)
    baseline, candidate = output / "baseline.json", output / "candidate.json"
    for implementation, result in zip(IMPLEMENTATIONS, (baseline, candidate)):
        bench(config_path, implementation, result)

    report = output / "report.md"
    write_report(baseline, candidate, report, config=config_path)
    if plan["profile"]:
        left = collect(config_path, IMPLEMENTATIONS[0], output / "profile-baseline")
        right = collect(config_path, IMPLEMENTATIONS[1], output / "profile-candidate")
        write_report(baseline, candidate, report, profiles=(left, right), config=config_path)
    return report
