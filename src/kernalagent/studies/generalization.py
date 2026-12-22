"""Run a frozen suite of single proposals and summarize its portable evidence."""

import hashlib
import json
from pathlib import Path
from shutil import unpack_archive
from tempfile import TemporaryDirectory
from time import sleep
from uuid import uuid4

from kernalagent.agent.decision import CallJournal
from kernalagent.benchmarking.experiment import load_object, save_result
from kernalagent.agent.model_api import model_settings
from kernalagent.benchmarking.pair import fingerprint
from kernalagent.studies.calibration import summarize_runs
from kernalagent.runtime.inputs import validate_inputs
from kernalagent.runtime.trials import FASTER
from kernalagent.agent.search import search_limits
from kernalagent.runtime.trials import cached
from kernalagent.evidence.verify import open_source_evidence, verify_source_evidence
from kernalagent.evidence.archive import export_source_zip, redact
from kernalagent.workbench.service import Workbench

REPEATS = ("repeat-1", "repeat-2", "repeat-3")


def suite_plan(suite, strategy):
    model = model_settings("planner")
    cases, documents = [], {}
    for item in load_object(suite)["cases"]:
        name = item["id"]
        if not name.isascii() or not name.replace("_", "").isalnum() or name in documents:
            raise ValueError(f"expected a unique alphanumeric suite case ID: {name}")
        source = (suite.parent / item["source"]).read_text(encoding="utf-8")
        inputs = (suite.parent / item["inputs"]).read_text(encoding="utf-8")
        settings = validate_inputs(json.loads(inputs), source, item["entry"])
        names = {case["name"] for case in settings["scenarios"]}
        hidden = set(item["holdouts"])
        if not hidden or not hidden < names:
            raise ValueError(f"{name} requires both visible and hidden scenarios")
        cases.append({**item, **search_limits(settings, 1, None),
                      "visible": sorted(names - hidden),
                      "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
                      "inputs_sha256": hashlib.sha256(inputs.encode()).hexdigest()})
        documents[name] = (source, inputs)
    return {"protocol": 2, "proposal_strategy": strategy, "model": model["planner_model"],
            "api_config_sha256": fingerprint(model), "cases": cases}, documents


def run_suite(suite, output, *, strategy="contextual"):
    plan, documents = suite_plan(suite, strategy)
    sealed, _ = cached(output / "plan.json", fingerprint(plan), lambda: {
        **plan, "run_ids": {item["id"]: {phase: uuid4().hex for phase in ("rules", "model", *REPEATS)}
                            for item in plan["cases"]}})
    service = Workbench(output / "runs")

    def run(item, phase, **proposal):
        name = item["id"]
        run_id = sealed["run_ids"][name][phase]
        service.submit_source(run_id, Path(item["source"]).name, *documents[name], item["entry"], item["goal"],
                              "planner" if phase == "model" else "rules", max_candidates=1,
                              pair_budget=item["pair_budget"], generation="rules", **proposal)
        status = service.status(run_id)
        if status["status"] == "recoverable":
            service.resume(run_id)
            status = service.status(run_id)
        while status["status"] == "running":
            sleep(0.25)
            status = service.status(run_id)
        if status["status"] != "finished":
            raise RuntimeError(f"{name}/{phase} ({run_id}) {status['status']}: {status['job']['error'] or 'worker exited'}")
        folder = service.run_dir(run_id)
        archive = output / name / f"{phase}.zip"
        archive.parent.mkdir(exist_ok=True)
        archive.write_bytes(export_source_zip(folder))
        if phase == "model":
            save_result(archive.with_name("api.json"), {"calls": redact(CallJournal(folder / "journal.sqlite3", run_id).records())})
        with open_source_evidence(archive) as (bundle, _):
            return load_object(bundle / "summary.json")

    by_rules = {item["id"]: run(item, "rules") for item in sealed["cases"]}
    for item in sealed["cases"]:
        baseline = by_rules[item["id"]]
        if baseline["selection"]["eligible"]:
            if baseline["recommended"]:
                for phase in REPEATS:
                    run(item, phase)
            continue
        primary = run(item, "model", model_proposal=True, holdouts=item["holdouts"], proposal_strategy=strategy)
        if primary["recommended"]:
            with TemporaryDirectory(prefix="ka-g-") as temporary:
                unpack_archive(output / item["id"] / "model.zip", temporary)
                for phase in REPEATS:
                    run(item, phase, proposal_from=Path(temporary))
    summary = summarize_suite(output)
    save_result(output / "summary.json", summary)
    return summary


def summarize_suite(output):
    record = load_object(output / "plan.json")
    plan = record["result"]
    if fingerprint(plan) != record["sha256"]:
        raise ValueError("suite plan fingerprint differs")
    rows = []
    for item in plan["cases"]:
        name = item["id"]
        with TemporaryDirectory(prefix="ka-g-") as temporary:
            def unpack(phase):
                folder = Path(temporary) / phase
                unpack_archive(output / name / f"{phase}.zip", folder)
                run = load_object(folder / "summary.json")
                keys = ("entry", "source_sha256", "inputs_sha256")
                if (any(run[key] != item[key] for key in keys) or run["run_id"] != plan["run_ids"][name][phase] or
                        any(run["limits"][key] != item[key] for key in ("max_candidates", "pair_budget"))):
                    raise ValueError(f"suite evidence differs from frozen case: {name}/{phase}")
                return folder, run

            def calibration_fields(folder, primary, *, model):
                repeats = [unpack(phase) for phase in REPEATS]
                calibration = summarize_runs([folder, *(location for location, _ in repeats)])
                if model and any(run["proposal"]["frozen"]["run_id"] != primary["run_id"] or run["costs"]["models"]["model_calls"]
                                 for _, run in repeats):
                    raise ValueError(f"{name}: a repeat did not use the sealed primary proposal")
                return {"calibration": calibration, "repeat_evidence": [f"{name}/{phase}.zip" for phase in REPEATS],
                        "repeat_elapsed_ms": [run["elapsed_current_process_ms"] for _, run in repeats],
                        "repeat_costs": [run["costs"] for _, run in repeats],
                        "stable_acceleration": all(measured["verdict"] == FASTER
                                                   for scene in calibration["scenarios"].values() for measured in scene["runs"])}

            folder, baseline = unpack("rules")
            row = {"id": name, "family": item["family"], "case_type": item["case_type"],
                   "rule_candidates": baseline["selection"]["eligible"], "rule_result": baseline["stop"],
                   "rule_rejections": baseline["selection"]["rejected"], "runtime": baseline["runtime"],
                   "rule_evidence": f"{name}/rules.zip"}
            rows.append(row)
            if row["rule_candidates"] and plan["protocol"] >= 2 and baseline["recommended"]:
                row.update(calibration_fields(folder, baseline, model=False))
            else:
                verify_source_evidence(folder)
            if row["rule_candidates"]:
                continue
            folder, primary = unpack("model")
            (trial,) = primary["attempts"]
            (choice,) = primary["choices"]
            audit = choice["audit"]
            if (baseline["runtime"] != primary["runtime"] or primary["proposal"]["frozen"] is not None or
                    primary["proposal"]["holdouts"] != sorted(item["holdouts"]) or
                    primary["proposal"].get("strategy", "legacy") != plan.get("proposal_strategy", "legacy") or
                    (audit["source"], audit["model"]) != ("real_api", plan["model"])):
                raise ValueError(f"{name}: API, holdouts or runtime differ from the frozen suite")
            row.update(valid_patch=choice["proposal"] is not None, outcome=trial["outcome"],
                       rejection=audit.get("detail", audit.get("reason")), correctness=trial["correctness"],
                       visible=item["visible"], holdouts=item["holdouts"], measurements={
                           label: {key: measured[key] for key in
                                   ("baseline_ms", "candidate_ms", "threshold_ms", "speedup", "deltas_ms", "verdict")}
                           for label, measured in trial["measurements"].items()},
                       costs=primary["costs"], elapsed_ms=primary["elapsed_current_process_ms"],
                       model_evidence=f"{name}/model.zip", stable_acceleration=False)
            if primary["recommended"]:
                row.update(calibration_fields(folder, primary, model=True))
            else:
                verify_source_evidence(folder)

    return {"model": plan["model"], "proposal_strategy": plan.get("proposal_strategy", "legacy"),
            "rows": rows, **suite_metrics(rows)}


def suite_metrics(rows):
    attempted = [row for row in rows if row.get("costs", {}).get("models", {}).get("model_calls")]
    patched = [row for row in attempted if row["valid_patch"]]
    return {"counts": {"cases": len(rows), "rule_covered": sum(bool(row["rule_candidates"]) for row in rows),
                       "model_attempted": len(attempted)}, "rates": {
        "valid_patch": {"passed": len(patched), "total": len(attempted)},
        "hidden_pass_given_patch": {"passed": sum(all(row["correctness"][label]["passed"] for label in row["holdouts"])
                                                 for row in patched), "total": len(patched)},
        "stable_acceleration": {"passed": sum(row.get("stable_acceleration", False) for row in rows), "total": len(rows)},
        "stable_acceleration_given_model": {"passed": sum(row["stable_acceleration"] for row in attempted),
                                            "total": len(attempted)}}}
