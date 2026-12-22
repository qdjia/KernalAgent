"""Export committed experiments with their inputs and verify them without a GPU or API."""

import hashlib
import re
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path, PurePosixPath
from shutil import copyfile, copytree, ignore_patterns
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from kernelagent.benchmarking.experiment import load_object, save_result, save_text
from kernelagent.benchmarking.pair import check_output_path, pair_directory, pair_identity, read_completed_pair, spec_document
from kernelagent.agent.model_api import CONNECTION_FIELDS
from kernelagent.agent.facts import INCONCLUSIVE
from kernelagent.benchmarking.rounds import initial_pairs, make_pair_spec, read_saved_plan, save_plan, summarize_scenario, write_experiment_outputs


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def committed_pairs(directory, plan):
    result = {}
    for scene in plan["scenarios"]:
        specs = list(initial_pairs(plan, scene))
        baseline_names = (plan["baseline"], *plan["also_compare"])
        for baseline in baseline_names:
            folder = directory / scene["name"] / "ab" / baseline
            numbers = sorted(int(path.parent.name) for path in folder.glob("*/complete.json") if path.parent.name.isdecimal())
            if numbers != list(range(1, len(numbers) + 1)):
                raise ValueError(f"{folder}: the committed A/B rounds are not contiguous")
            specs.extend(make_pair_spec(plan, scene, "ab", baseline, n) for n in numbers if n > plan["rounds"])
        result[scene["name"]] = [(spec, read_completed_pair(spec, directory)) for spec in specs]
    return result


def measurements_at(directory, plan):
    grouped = committed_pairs(directory, plan)
    return [summarize_scenario(plan, scene, grouped[scene["name"]]) for scene in plan["scenarios"]]


def comparison_rows(measurements):
    return {item["name"]: item["comparisons"] for item in measurements}


def public_record(value, configs):
    if isinstance(value, list):
        return [public_record(item, configs) for item in value]
    if isinstance(value, dict):
        result = {key: public_record(item, configs) for key, item in value.items() if key.lower() not in CONNECTION_FIELDS}
        scenario = result.get("scenario")
        if isinstance(scenario, str) and scenario in configs and "config" in result:
            result["config"] = configs[scenario]
        return result
    if isinstance(value, str):
        return re.sub(r"(?i)\b[A-Z]:[\\/][^\r\n\"<>|]*", "<local path>", value)
    return value


def copy_pair(spec, pair, source, portable, destination, origin_files):
    target = pair_directory(portable, destination)
    document = spec_document(portable, target)
    document["config"] = document["config"].replace("\\", "/")
    save_result(target / "spec.json", document)
    identity = {**pair_identity(portable, document), "attempt": pair["attempt"]}
    attempt = target / "attempts" / f"{pair['attempt']:06d}"
    save_result(attempt / "attempt.json", identity)
    artifacts = []
    for run in pair["runs"]:
        original = run["file"]
        path = attempt / original.name
        raw = public_record(load_object(original), {})
        save_result(path, {**raw, "pair_execution": {**identity, "slot": run["slot"]}})
        artifacts.append({"file": path.relative_to(target).as_posix(), "sha256": sha256(path)})
        origin_files.append({"source": original.relative_to(source).as_posix(), "source_sha256": run["sha256"],
                             "packaged": path.relative_to(destination).as_posix()})
    save_result(target / "complete.json", {**identity, "artifacts": artifacts})


def pack_evidence(source: Path, destination: Path) -> Path:
    source, destination = source.resolve(), destination.resolve()
    source_plan, digest = read_saved_plan(source / "plan.json")
    decisions = load_object(source / "decisions.json")
    summary = load_object(source / "summary.json")
    grouped = committed_pairs(source, source_plan)
    if (decisions["run_id"] != source_plan["run_id"] or summary["run_id"] != source_plan["run_id"]
        or sum(map(len, grouped.values())) != summary["task"]["used_budget"]):
        raise ValueError("task report, decisions and committed pairs differ")
    for group in grouped.values():
        for spec, _ in group:
            check_output_path(pair_directory(spec, destination) / "attempts/000001/2-torch_builtin.json")
    destination.mkdir(parents=True, exist_ok=False)
    scenarios, origins = [], []
    for scene in source_plan["scenarios"]:
        config = scene["config"]
        target = destination / "inputs" / scene["name"] / "config.json"
        target.parent.mkdir(parents=True)
        copyfile(config, target)
        recorded = load_object(config).get("input_file")
        if recorded:
            relative = Path(recorded)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("portable input_file must be relative to its configuration directory")
            tensor = target.parent / relative
            tensor.parent.mkdir(parents=True, exist_ok=True)
            copyfile(config.parent / relative, tensor)
        scenarios.append({**scene, "config": target})
        for spec, pair in grouped[scene["name"]]:
            copy_pair(spec, pair, source, replace(spec, config=target), destination, origins)

    plan = {**source_plan, "scenarios": scenarios}
    save_plan(plan, destination)
    configs = {scene["name"]: scene["config"].relative_to(destination).as_posix() for scene in scenarios}
    rerun = {name: plan[name] for name in ("baseline", "candidate", "rounds", "also_compare")}
    save_result(destination / "rerun.json", {**rerun, "profile": False, "scenarios": [
        {"name": scene["name"], "config": configs[scene["name"]], "block_size": scene["block_size"],
         **{key: scene[key] for key in ("candidate", "backend_probe") if key in scene}} for scene in scenarios
    ]})
    save_result(destination / "decisions.json", public_record(decisions, configs))
    statuses = {pair["pair_id"]: pair["disposition"] for scene in summary["scenarios"] for phase in ("aa", "ab")
                for group in scene[phase].values() for pair in group if "disposition" in pair}
    save_result(destination / "origin.json", {"run_id": source_plan["run_id"], "source_plan_sha256": digest,
                                              "completion_dispositions": statuses, "raw_measurements": origins})
    measures = measurements_at(destination, plan)
    statistics = comparison_rows(measures)
    task = public_record(summary["task"], configs)
    expected = {item["name"]: item["comparisons"] for item in summary["scenarios"]}
    for scene, comparisons in statistics.items():
        for baseline, row in comparisons.items():
            original = dict(expected[scene][baseline])
            final = original.pop("verdict")
            original["verdict"] = original.pop("statistical_verdict", final)
            if row != original:
                raise ValueError(f"{scene}/{baseline}: recomputed statistics differ from the source report")
            row.update(statistical_verdict=row["verdict"], verdict=final)
    report = write_experiment_outputs(plan, measures, destination, intro=[
        "数据来自可核验的 CUDA 配对，GPU 和运行时版本见各场景。",
        "原始样本和计时条件保留，重新封存了相对路径和配对身份。",
        f"已执行 {task['used_budget']} 个配对，模式为 `{task['mode']}`。",
        f"**{task['verdict']}**。 [决策记录](decisions.json) · [复跑配置](rerun.json) · [原始 SHA-256](origin.json)", "",
    ], extra={"task": task})
    manifest = [f"{sha256(path)}  {path.relative_to(destination).as_posix()}"
                for path in sorted(destination.rglob("*")) if path.is_file()]
    save_text(destination / "SHA256SUMS", "\n".join(manifest) + "\n")
    return report


def verify_manifest(bundle):
    manifest = bundle / "SHA256SUMS"
    names = set()
    for entry in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = entry.split("  ", 1)
        path = (bundle / name).resolve()
        if (name in names or PurePosixPath(name).is_absolute() or not path.is_relative_to(bundle)
            or not path.is_file() or digest != sha256(path)):
            raise ValueError(f"evidence manifest mismatch: {name}")
        names.add(name)
    measured_files = {path.relative_to(bundle).as_posix() for path in bundle.rglob("*") if path.is_file() and path != manifest}
    if names != measured_files:
        raise ValueError("evidence manifest does not cover the complete directory")
    return names


@contextmanager
def expanded_evidence(source):
    """Unpack only the paired records of curated demos. The original manifest covers both parts."""
    packed = source / "records.zip"
    if not packed.is_file():
        yield source
        return
    with TemporaryDirectory(prefix="ka-pairs-") as tmp:
        directory = copytree(source, Path(tmp) / "b", ignore=ignore_patterns("records.zip"))
        try:
            with ZipFile(packed) as archive:
                for entry in archive.infolist():
                    target = directory / entry.filename
                    if target.exists() or not target.resolve().is_relative_to(directory):
                        raise ValueError("invalid or overlapping portfolio record")
                    archive.extract(entry, directory)
        except BadZipFile as exc:
            raise ValueError("invalid portfolio records") from exc
        yield directory


def verify_evidence(bundle: Path, output: Path | None = None) -> dict:
    bundle = bundle.resolve()
    if output is not None and output.resolve().is_relative_to(bundle):
        raise ValueError("write verification output outside the evidence bundle")
    if (bundle / "records.zip").is_file():
        with expanded_evidence(bundle) as folder:
            return verify_evidence(folder, output)
    names = verify_manifest(bundle)
    for scene in load_object(bundle / "plan.json")["scenarios"]:
        config = (bundle / scene["config"]).resolve()
        if not config.is_relative_to(bundle) or config.relative_to(bundle).as_posix() not in names:
            raise ValueError("experiment configuration is outside the verified evidence")
        recorded = load_object(config).get("input_file")
        if recorded:
            tensor = (config.parent / recorded).resolve()
            if not tensor.is_relative_to(bundle) or tensor.relative_to(bundle).as_posix() not in names:
                raise ValueError("recorded input is outside the verified evidence")
    plan, _ = read_saved_plan(bundle / "plan.json")
    measurements = measurements_at(bundle, plan)
    rows = comparison_rows(measurements)
    expected = load_object(bundle / "summary.json")
    for item in expected["scenarios"]:
        for baseline, comparison in item["comparisons"].items():
            statistical = {**comparison, "verdict": comparison["statistical_verdict"]}
            del statistical["statistical_verdict"]
            if "quality" in statistical:
                final = comparison["verdict"]
                if (final not in (statistical["verdict"], INCONCLUSIVE) or
                        expected["task"]["recommendations"][item["name"]][baseline]["verdict"] != final):
                    raise ValueError("recommendation conflicts with measured quality or task verdict")
            if rows[item["name"]][baseline] != statistical:
                raise ValueError(f"{item['name']}/{baseline}: recomputed statistics differ")
    result = {"run_id": plan["run_id"], "verified_files": len(names),
              "pairs": sum(len(pairs) for item in measurements for phase in ("aa", "ab") for pairs in item[phase].values()),
              "comparisons": rows}
    if output is not None:
        save_result(output, result)
    return result
