"""Fork one verified first attempt into two independent one-call revisions."""

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import ZipFile

from .decision import CallJournal
from .experiment import load_object, save_result
from .model_api import model_settings
from .pair import execution_lock, fingerprint
from .portfolio import sha256
from .source_execution import execution_signature, trace_bundle
from .source_runtime import measure_entry
from .source_search import run_source_search
from .source_task import cached, read_checkpoint, verify_source_evidence
from .workbench import export_source_zip, redact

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
        with TemporaryDirectory(prefix="ka-rs-") as temp, ZipFile(seed_path) as zip_file:
            seed = Path(temp)
            zip_file.extractall(seed)
            verify_source_evidence(seed)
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
                    with TemporaryDirectory(prefix="ka-rt-") as extracted, ZipFile(evidence) as zipped:
                        zipped.extractall(extracted)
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
        with TemporaryDirectory(prefix="ka-rv-") as temp:
            data = {}
            for mode in MODES:
                folder = Path(temp) / mode
                with ZipFile(root / name / mode / "evidence.zip") as zipped:
                    zipped.extractall(folder)
                verify_source_evidence(folder)
                summary = load_object(folder / "summary.json")
                (trial,) = summary["attempts"]
                (choice,) = summary["choices"]
                seed = summary["proposal"]["revision_seed"]
                if (seed["sha256"] != plan["seeds"][name] or seed["candidate_id"] != case["candidate"] or
                        seed["execution_feedback"] != (mode == "execution") or summary["run_id"] != plan["run_ids"][name][mode] or
                        choice["audit"]["model"] != plan["model"] or choice["audit"]["source"] != "real_api" or
                        summary["costs"]["models"]["model_calls"] != 1):
                    raise ValueError("revision study evidence differs from the frozen plan")
                data[mode] = (trial, choice, summary, folder)
            if data["execution"][1]["revision_feedback"] != data["existing"][1]["revision_feedback"]:
                raise ValueError("revision conditions do not share the same first-attempt feedback")
            trace = load_object(data["execution"][3] / "execution.json")["result"]
            for mode in MODES:
                trial, choice, summary, _ = data[mode]
                post = root / name / mode / "evaluation-trace.json"
                post_trace = load_object(post) if trial["measurements"] else None
                changed = None
                if post_trace:
                    if (post_trace["origin"]["run_id"] != summary["run_id"] or
                            post_trace["origin"]["candidate_sha256"] != trial["candidate_sha256"] or
                            {label: row["input_sha256"] for label, row in post_trace["scenarios"].items()} !=
                            {label: row["input_sha256"] for label, row in trace["scenarios"].items()}):
                        raise ValueError("evaluation trace does not match the evaluated patch")
                    changed = {label: execution_signature(row["candidate"]) != execution_signature(trace["scenarios"][label]["candidate"])
                               for label, row in post_trace["scenarios"].items()}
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
