"""Fork one verified first attempt into two independent one-call revisions."""

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from kernalagent.agent.decision import CallJournal
from kernalagent.benchmarking.experiment import load_object, save_result
from kernalagent.agent.model_api import model_settings
from kernalagent.benchmarking.pair import fingerprint
from kernalagent.evidence.portfolio import sha256
from kernalagent.analysis.execution import same_execution, validate_execution
from kernalagent.studies.calibration import trace_bundle
from kernalagent.runtime.inputs import measure_entry
from kernalagent.agent.runner import run_source_search
from kernalagent.runtime.trials import cached, read_checkpoint
from kernalagent.evidence.verify import open_source_evidence
from kernalagent.evidence.archive import export_source_zip, redact

MODES = ("existing", "execution")


def run_revision_study(specification, output):
    spec = load_object(specification)
    model = model_settings("planner")
    requests = {**spec, "api_config_sha256": fingerprint(model), "model": model["planner_model"],
                "seeds": {case["id"]: sha256(specification.parent / case["bundle"]) for case in spec["cases"]}}
    plan, _ = cached(output / "study.json", fingerprint(requests), lambda: {**requests, "run_ids": {
        case["id"]: {mode: uuid4().hex for mode in MODES} for case in spec["cases"]}})
    for case in plan["cases"]:
        name = case["id"]
        seed_path = specification.parent / case["bundle"]
        with open_source_evidence(seed_path) as (seed, _):
            summary = load_object(seed / "summary.json")
            for mode in MODES:
                folder = output / name / mode
                work = output / "work" / name / mode
                folder.mkdir(parents=True, exist_ok=True)
                work.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(seed_path, work / "seed.zip")
                job = {"run_id": plan["run_ids"][name][mode], "entry": summary["entry"], "goal": plan["goal"],
                       "filename": summary["proposal"]["filename"], "mode": "planner", "max_candidates": 1,
                       "budget": summary["limits"]["pairs_per_candidate"], "source_sha256": summary["source_sha256"],
                       "inputs_sha256": summary["inputs_sha256"], "proposal": {**summary["proposal"], "frozen": None,
                       "revision_seed": {"run_id": summary["run_id"], "candidate_id": case["candidate"],
                                         "sha256": plan["seeds"][name], "execution_feedback": mode == "execution"}}}
                if not (work / "summary.json").is_file():
                    run_source_search(work, job, seed / "original.py", seed / "input-spec.json", measure=measure_entry)
                evidence = folder / "evidence.zip"
                if not evidence.is_file():
                    evidence.write_bytes(export_source_zip(work))
                save_result(folder / "api.json", {"calls": redact(CallJournal(work / "journal.sqlite3", job["run_id"]).records())})
                result = load_object(work / "summary.json")
                (trial,) = result["attempts"]
                if trial["measurements"] and not (folder / "evaluation-trace.json").is_file():
                    with TemporaryDirectory(prefix="ka-rt-") as extracted:
                        shutil.unpack_archive(evidence, extracted)
                        save_result(folder / "evaluation-trace.json", trace_bundle(Path(extracted), trial["candidate_id"]))
    result = summarize_revision_study(output)
    save_result(output / "summary.json", result)
    return result


def summarize_revision_study(root):
    record = load_object(root / "study.json")
    plan = read_checkpoint(root / "study.json", record["identity"])
    rows = []
    for case in plan["cases"]:
        name = case["id"]
        data = {}
        for mode in MODES:
            with open_source_evidence(root / name / mode / "evidence.zip") as (folder, _):
                summary = load_object(folder / "summary.json")
                (trial,) = summary["attempts"]
                (choice,) = summary["choices"]
                seed = summary["proposal"]["revision_seed"]
                if (seed["sha256"] != plan["seeds"][name] or seed["candidate_id"] != case["candidate"] or
                        seed["execution_feedback"] != (mode == "execution") or summary["run_id"] != plan["run_ids"][name][mode] or
                        choice["audit"]["model"] != plan["model"] or choice["audit"]["source"] != "real_api" or
                        summary["costs"]["models"]["model_calls"] != 1):
                    raise ValueError("revision study evidence differs from the frozen plan")
                post = None
                if trial["measurements"]:
                    post = load_object(root / name / mode / "evaluation-trace.json")
                    profiles = load_object(folder / "profile.json")["result"]
                    visible = {r["name"]: r["input_sha256"] for r in profiles if r["name"] not in summary["proposal"]["holdouts"]}
                    validate_execution(post, summary["entry"], visible, (folder / "original.py").read_bytes().decode(),
                                       (folder / trial["folder"] / "candidate.py").read_bytes().decode(),
                                       legacy="run_id" not in load_object(folder / "plan.json")["result"])
                data[mode] = (trial, choice, summary, post)
                if mode == "execution":
                    trace = load_object(folder / "execution.json")["result"]
        if data["execution"][1]["revision_feedback"] != data["existing"][1]["revision_feedback"]:
            raise ValueError("revision conditions do not share the same first-attempt feedback")
        for mode in MODES:
            trial, choice, summary, post_trace = data[mode]
            changed = None
            if post_trace:
                if (post_trace["origin"]["run_id"] != summary["run_id"] or
                        post_trace["origin"]["candidate_sha256"] != trial["candidate_sha256"] or
                        {label: row["input_sha256"] for label, row in post_trace["scenarios"].items()} !=
                        {label: row["input_sha256"] for label, row in trace["scenarios"].items()}):
                    raise ValueError("evaluation trace does not match the evaluated patch")
                changed = {}
                for label, row in post_trace["scenarios"].items():
                    same = same_execution(row["candidate"], trace["scenarios"][label]["candidate"])
                    changed[label] = None if same is None else not same
            rows.append({"id": name, "mode": mode, "seed": summary["proposal"]["revision_seed"],
                         "valid_patch": choice["proposal"] is not None, "keep_original": choice.get("keep_original"),
                         "outcome": trial["outcome"], "correctness": trial["correctness"], "execution_changed_vs_seed": changed,
                         "rejection": choice["audit"].get("detail", choice["audit"].get("reason")),
                         "performance": {label: {key: value for key, value in row.items() if key not in ("pairs", "reused_pairs")}
                                         for label, row in trial["measurements"].items()},
                         "costs": summary["costs"], "feedback_trace_ms": trace["trace_wall_ms"] if mode == "execution" else 0,
                         "evaluation_trace_ms": post_trace["trace_wall_ms"] if post_trace else 0,
                         "evidence": f"{name}/{mode}/evidence.zip"})
    return {"model": plan["model"], "rows": rows}
