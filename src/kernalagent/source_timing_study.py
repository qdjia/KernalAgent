"""Compare frozen source on independent CUDA workers using a sealed A/A pilot."""

import json
import math
import subprocess
import sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4
from zipfile import ZipFile

from .experiment import load_object, save_result
from .pair import execution_lock, fingerprint
from .portfolio import sha256
from .source_calibration import stable_verdict
from .source_replay import captured_digests
from .source_runtime import load_entry, materialize_cases, validate_inputs
from .source_task import (aa_threshold, all_faster, cached, check_candidate, measure_pairs, open_source_evidence, pair_schedule,
                          read_checkpoint, sysinfo, verify_bound_pair, verify_measurements, verify_source_evidence)
from .workbench import export_source_zip

TIMING = "untraced current-stream CUDA Events per call, elapsed block divided by its call count"
PROTOCOLS = ("original", "calibrated")


def frozen_sources(bundle, candidate=None, *, same=False):
    proof = verify_source_evidence(bundle)
    summary = load_object(bundle / "summary.json")
    if candidate is None:
        trial, = summary["attempts"]
    else:
        trial = next(row for row in summary["attempts"] if row["candidate_id"] == candidate)
    if not trial["measurements"]:
        raise ValueError("frozen timing comparisons require an already measured source candidate")
    baseline = bundle / "original.py"
    patch = baseline if same else bundle / trial["folder"] / "candidate.py"
    identity = {"run_id": proof["run_id"], "entry": summary["entry"], "source_sha256": sha256(baseline),
                "inputs_sha256": summary["inputs_sha256"], "candidate_id": "identical" if same else trial["candidate_id"],
                "candidate_sha256": sha256(patch)}
    return identity, {"baseline": baseline, "candidate": patch}, bundle / "input-spec.json"


def unpack_origin(root, plan, case, folder):
    seed = plan["origins"]["main" if case == "negative" else case]
    archive = root / seed["file"]
    if sha256(archive) != seed["sha256"]:
        raise ValueError(f"frozen origin fingerprint changed: {case}")
    with ZipFile(archive) as zipped:
        zipped.extractall(folder)
    return frozen_sources(folder, seed["candidate"], same=case == "negative")


def binding(plan, label, digests):
    return {"candidate_id": plan["origin"]["candidate_id"], "candidate_sha256": plan["origin"]["candidate_sha256"],
            "scenario": label, "input_sha256": digests, "condition_sha256": fingerprint(plan)}


def block_size(run, pilot):
    if run["protocol"] == "calibrated":
        return pilot["selected_block_size"]
    return run.get("block_size", pilot["original_block_size"])


def run_once(root, run, plan, calibration):
    import torch

    directory = root / "work" / run["name"]
    with TemporaryDirectory(prefix="ka-t-") as temporary:
        origin, paths, specification = unpack_origin(root, plan, run["case"], Path(temporary))
        raw = load_object(specification)
        source = paths["baseline"].read_bytes().decode("utf-8")
        block = block_size(run, calibration)
        settings = validate_inputs({**raw, "block_size": block}, source, origin["entry"])
        with execution_lock(directory.with_suffix(".lock")), execution_lock(Path.home() / ".kernalagent/gpu-benchmark.lock"), torch.no_grad():
            if directory.exists():
                # A partial worker cannot count as one independent process.
                directory.rename(directory.with_name(f"{directory.name}-interrupted-{uuid4().hex[:8]}"))
            directory.mkdir()
            started = perf_counter()
            conditions = {**run, "origin": origin, "runtime": sysinfo(), "block_size": settings["block_size"], "timing": TIMING}
            cached(directory / "plan.json", fingerprint(conditions), lambda: conditions)
            for name, source_path in (("original.py", paths["baseline"]), ("candidate.py", paths["candidate"]),
                                      ("input-spec.json", specification)):
                (directory / name).write_bytes(source_path.read_bytes())
            functions = {role: load_entry(path.read_bytes().decode("utf-8"), path, origin["entry"]) for role, path in paths.items()}
            cases, _ = materialize_cases(settings, raw, include_references=False)
            checks, results = {}, {}
            for case, inputs, digests in cases:
                label = case["name"]
                identity = binding(conditions, label, digests)
                check, _ = cached(directory / f"check-{label}.json", fingerprint(identity),
                                  lambda: check_candidate(functions["baseline"], functions["candidate"], inputs, settings))
                if not check["passed"]:
                    raise ValueError(f"{run['name']}/{label} failed correctness: {check['reason']}")
                checks[label] = check
                results[label] = measure_pairs(directory, label, functions, inputs, settings, fingerprint(identity),
                                               lambda *_: None, binding=identity, quality=bool(run.get("quality_version")))
            pairs = [pair for measured in results.values() for pair in measured["pairs"]]
            result = {"timing_comparison": conditions, **{key: origin[key] for key in ("source_sha256", "inputs_sha256", "entry")},
                      "run_id": run["run_id"], "inputs": settings, "correctness": checks, "measurements": results,
                      "completed_pairs": len(pairs), "reused_pairs": sum(row["reused_pairs"] for row in results.values()),
                      "review": None, "recommended": all_faster(results),
                      "model_calls": 0, "wall_ms": (perf_counter() - started) * 1000,
                      "pair_wall_ms": sum(pair["gpu_wall_ms"] for pair in pairs)}
            save_result(directory / "summary.json", result)


def verify_timing_run(bundle, summary, names):
    conditions = summary["timing_comparison"]
    origin = conditions["origin"]
    code = (bundle / "original.py").read_bytes().decode("utf-8")
    raw = load_object(bundle / "input-spec.json")
    settings = validate_inputs({**raw, "block_size": conditions["block_size"]}, code, origin["entry"])
    if (settings != summary["inputs"] or summary["run_id"] != conditions["run_id"] or
            sha256(bundle / "candidate.py") != origin["candidate_sha256"] or summary["model_calls"] != 0 or
            any(origin[key] != summary[key] for key in ("source_sha256", "inputs_sha256", "entry")) or
            read_checkpoint(bundle / "plan.json", fingerprint(conditions)) != conditions or conditions["timing"] != TIMING):
        raise ValueError("frozen timing run differs from its plan")
    if conditions["case"] == "negative" and origin["candidate_sha256"] != origin["source_sha256"]:
        raise ValueError("negative control must use identical code")
    if set(summary["measurements"]) != {case["name"] for case in settings["scenarios"]}:
        raise ValueError("timing run lacks scenarios")
    wall, files = 0.0, set()
    for case in settings["scenarios"]:
        label = case["name"]
        result = summary["measurements"][label]
        digests = captured_digests(case) if "capture" in case else result["pairs"][0]["binding"]["input_sha256"]
        identity = binding(conditions, label, digests)
        verify_measurements(bundle, result, identity, settings, files, quality=bool(conditions.get("quality_version")))
        for pair in result["pairs"]:
            wall += pair["gpu_wall_ms"]
        check = read_checkpoint(bundle / f"check-{label}.json", fingerprint(identity))
        if check != summary["correctness"][label] or not check["passed"]:
            raise ValueError(f"invalid timing correctness evidence: {label}")
    if files != {name for name in names if name.startswith("pairs/")} or len(files) != summary["completed_pairs"]:
        raise ValueError("counted pairs differ from the timing run")
    if not math.isclose(wall, summary["pair_wall_ms"]):
        raise ValueError("timing wall cost differs from the pairs")
    if summary["recommended"] != all_faster(summary["measurements"]):
        raise ValueError("recommended patch differs from the timing comparisons")
    return {"run_id": summary["run_id"], "pairs": len(files), "verified_files": len(names), "recommended": summary["recommended"]}


def calibrate(root, plan):
    import torch

    started = perf_counter()
    directory = root / "pilot"
    with TemporaryDirectory(prefix="ka-t-") as temporary, execution_lock(Path.home() / ".kernalagent/gpu-benchmark.lock"), torch.no_grad():
        origin, paths, specification = unpack_origin(root, plan, "main", Path(temporary))
        source = paths["baseline"].read_bytes().decode("utf-8")
        raw = load_object(specification)
        settings = validate_inputs(raw, source, origin["entry"])
        cases, _ = materialize_cases(settings, raw, include_references=False)
        label = plan["visible"]
        _, inputs, digests = next(item for item in cases if item[0]["name"] == label)
        original = settings["block_size"]
        fn = load_entry(source, paths["baseline"], origin["entry"])
        runtime = sysinfo()
        trials = []
        for size in (original, *plan["blocks"]):
            conditions = {"origin": {**origin, "candidate_id": "pilot", "candidate_sha256": origin["source_sha256"]},
                          "runtime": runtime, "block_size": size, "timing": TIMING, "visible": label}
            identity = binding(conditions, label, digests)
            pilot_settings = validate_inputs({**raw, "block_size": size}, source, origin["entry"])
            row = measure_pairs(directory / str(size), label, {"baseline": fn}, inputs, pilot_settings,
                                fingerprint(identity), lambda *_: None, binding=identity, compare=False)
            trials.append({"conditions": conditions, "samples": settings["samples"], "rounds": settings["rounds"], **row})
    return {"selected_block_size": select_block(trials[1:]), "original_block_size": original, "trials": trials,
            "rule": "lowest A/A threshold on the visible baseline among the prespecified non-original blocks; ties favor smaller blocks",
            "wall_ms": (perf_counter() - started) * 1000, "model_calls": 0}


def select_block(trials):
    best = min(trials, key=lambda row: (row["threshold_ms"], row["conditions"]["block_size"]))
    return best["conditions"]["block_size"]


def verify_pilot(root, plan, pilot):
    pilot_digests = pilot["trials"][0]["pairs"][0]["binding"]["input_sha256"]
    for row in pilot["trials"]:
        conditions, pairs = row["conditions"], row["pairs"]
        size, label = conditions["block_size"], plan["visible"]
        identity = binding(conditions, label, pilot_digests)
        schedule = pair_schedule(label, row["rounds"], aa_roles=("baseline",), compare=False)
        for pair, scheduled in zip(pairs, schedule, strict=True):
            verify_bound_pair(root / "pilot" / str(size), f"pairs/{scheduled[0]}.json", pair, scheduled, identity, row["samples"])
        if aa_threshold(pairs) != row["threshold_ms"]:
            raise ValueError("A/A pilot threshold differs")
    if (pilot["model_calls"] != 0 or [row["conditions"]["block_size"] for row in pilot["trials"]] !=
            [pilot["original_block_size"], *plan["blocks"]] or select_block(pilot["trials"][1:]) != pilot["selected_block_size"]):
        raise ValueError("A/A pilot choice differs")


def run_study(specification, output):
    spec = load_object(specification)
    if spec["repetitions"] < 3:
        raise ValueError("timing study requires at least three independent runs per protocol and control")
    cases = ("main", "positive", *spec.get("additional", []))
    if len(set(cases)) != len(cases) or any(not key.isidentifier() or key == "negative" for key in cases):
        raise ValueError("timing cases require unique identifiers; negative is reserved")
    origins = {}
    for case in cases:
        item = spec[case]
        source = specification.parent / item["bundle"]
        copy = output / "origins" / f"{case}.zip"
        copy.parent.mkdir(parents=True, exist_ok=True)
        if not copy.exists():
            copy.write_bytes(source.read_bytes())
        origins[case] = {"file": copy.relative_to(output).as_posix(), "sha256": sha256(source), "candidate": item["candidate"]}
        if spec.get("quality_version") == 1:
            with ZipFile(copy) as archive:
                origins[case]["block_size"] = json.loads(archive.read("summary.json"))["inputs"]["block_size"]
    conditions = {"origins": origins, "visible": spec["visible"], "blocks": spec["blocks"], "repetitions": spec["repetitions"]}

    def schedule(case, protocol, rep):
        run = dict(name=f"{case}-{protocol}-{rep}", case=case, protocol=protocol, repeat=rep, run_id=uuid4().hex)
        origin = origins["main" if case == "negative" else case]
        if "block_size" in origin:
            run["quality_version"] = 1
            if protocol == "original":
                run["block_size"] = origin["block_size"]
        return run

    plan, _ = cached(output / "study.json", fingerprint(conditions), lambda: {
        **conditions, "runs": [schedule(case, protocol, rep)
                               for rep in range(1, spec["repetitions"] + 1) for case in (*cases, "negative")
                               for protocol in (PROTOCOLS if rep % 2 else PROTOCOLS[::-1])]})
    pilot, _ = cached(output / "calibration.json", fingerprint(plan), lambda: calibrate(output, plan))
    verify_pilot(output, plan, pilot)
    for run in plan["runs"]:
        archive = output / "runs" / f"{run['name']}.zip"
        if archive.exists():
            continue
        print(f"{run['name']} ({run['run_id']})", file=sys.stderr, flush=True)
        work = output / "work" / run["name"]
        if not (work / "summary.json").is_file():
            subprocess.run([sys.executable, "-m", "kernalagent.source_timing_study", str(output), run["name"]], check=True)
        archive.parent.mkdir(exist_ok=True)
        archive.write_bytes(export_source_zip(work))
    summary = summarize_study(output)
    save_result(output / "summary.json", summary)
    return summary


def summarize_study(root):
    checkpoint = load_object(root / "study.json")
    plan = read_checkpoint(root / "study.json", checkpoint["identity"])
    pilot = read_checkpoint(root / "calibration.json", fingerprint(plan))
    verify_pilot(root, plan, pilot)
    rows, digests = [], {}
    for run in plan["runs"]:
        archive = root / "runs" / f"{run['name']}.zip"
        with open_source_evidence(archive) as (bundle, _):
            summary = load_object(bundle / "summary.json")
            comparison = summary["timing_comparison"]
            block = block_size(run, pilot)
            if (comparison["block_size"] != block or any(comparison[key] != value for key, value in run.items()) or
                    summary["reused_pairs"]):
                raise ValueError("formal run differs from the independent study plan")
            inputs = {label: row["pairs"][0]["binding"]["input_sha256"] for label, row in summary["measurements"].items()}
            if inputs != digests.setdefault(run["case"], inputs):
                raise ValueError("formal run input fingerprints differ")
            scenes = {label: {key: value for key, value in row.items() if key not in ("pairs", "reused_pairs")}
                      for label, row in summary["measurements"].items()}
            rows.append({**run, "origin": comparison["origin"], "runtime": comparison["runtime"], "block_size": block,
                         "pair_wall_ms": summary["pair_wall_ms"], "worker_wall_ms": summary["wall_ms"],
                         "evidence": archive.relative_to(root).as_posix(), "scenarios": scenes})
    with TemporaryDirectory(prefix="ka-s-") as folder:
        origins = {case: unpack_origin(root, plan, case, Path(folder) / case)[0] for case in (*plan["origins"], "negative")}
    if any(row["origin"] != origins[row["case"]] or row["runtime"] != rows[0]["runtime"] for row in rows):
        raise ValueError("studied origin or runtime differs between runs")
    if (digests["main"] != digests["negative"] or any(
            row["conditions"]["origin"]["source_sha256"] != origins["main"]["source_sha256"] or
            row["conditions"]["origin"]["inputs_sha256"] != origins["main"]["inputs_sha256"] or
            row["conditions"]["runtime"] != rows[0]["runtime"] or
            row["pairs"][0]["binding"]["input_sha256"] != digests["main"][plan["visible"]] for row in pilot["trials"])):
        raise ValueError("pilot inputs or identical-control inputs differ from the main run")
    if len({row["run_id"] for row in rows}) != len(rows):
        raise ValueError("study run IDs must be independent")
    comparisons = {}
    for case in origins:
        comparisons[case] = {}
        for mode in PROTOCOLS:
            runs = [row for row in rows if (row["case"], row["protocol"]) == (case, mode)]
            comparisons[case][mode] = {"pair_wall_ms": sum(row["pair_wall_ms"] for row in runs), "scenarios": {}}
            for label in runs[0]["scenarios"]:
                scenarios = [row["scenarios"][label] for row in runs]
                verdicts = [row["verdict"] for row in scenarios]
                comparisons[case][mode]["scenarios"][label] = {
                    "verdict": stable_verdict(verdicts),
                    "verdicts": verdicts, "median_threshold_ms": median(row["threshold_ms"] for row in scenarios)}
    return {"calibration": {key: value for key, value in pilot.items() if key != "trials"},
            "model_calls": 0, "runs": rows, "comparisons": comparisons}


if __name__ == "__main__":
    root, name = Path(sys.argv[1]), sys.argv[2]
    plan = load_object(root / "study.json")["result"]
    pilot = load_object(root / "calibration.json")["result"]
    run_once(root, next(run for run in plan["runs"] if run["name"] == name), plan, pilot)
