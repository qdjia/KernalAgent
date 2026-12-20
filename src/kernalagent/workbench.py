"""Local workbench services shared by Streamlit and its worker process."""

import hashlib
import io
import os
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time
from uuid import uuid4
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

from .experiment import load_case, load_object, save_result, save_text
from .model_api import MODES
from .pair import execution_lock
from .portfolio import CONNECTION_FIELDS, pack_evidence, sha256, verify_evidence
from .rounds import candidate_for, initial_pairs, read_saved_plan

REPO = Path(__file__).resolve().parents[2]
PLANS = {"attention": REPO / "portfolio/attention/plan.json", "softmax": REPO / "portfolio/live/plan.json"}
DEMO = REPO / "portfolio/attention"
SOURCE_DEMOS = {
    "SmolLM2 RMSNorm 实测输入": ("llama_rms_norm", REPO / "portfolio/source-rmsnorm/evidence.zip"),
    "SmolLM2 Eager Attention 实测输入": ("llama_eager_attention", REPO / "portfolio/source-eager-attention/evidence.zip"),
    "残差更新 · 模型提案样例": ("residual_update", REPO / "portfolio/source-model-proposal/evidence.zip"),
    "Normalized Blend · 保留原实现": ("normalized_blend", REPO / "portfolio/source-proposal-revision/normalized_blend/evidence.zip"),
}
SOURCE_CALIBRATIONS = {
    "llama_rms_norm": REPO / "portfolio/source-rmsnorm/calibration/summary.json",
    "llama_eager_attention": REPO / "portfolio/source-eager-attention/summary.json",
    "residual_update": REPO / "portfolio/source-model-proposal/summary.json",
}


def read_source_example(bundle):
    from .source_replay import MAX_INPUT_SPEC

    try:
        with ZipFile(bundle) as package:
            manifest = dict(reversed(line.split("  ", 1)) for line in package.read("SHA256SUMS").decode().splitlines())
            records = []
            for name, limit in (("original.py", 128 * 1024), ("input-spec.json", MAX_INPUT_SPEC)):
                if package.getinfo(name).file_size > limit:
                    raise ValueError(f"capture fixture is too large: {name}")
                content = package.read(name)
                if hashlib.sha256(content).hexdigest() != manifest[name]:
                    raise ValueError(f"capture fixture checksum differs: {name}")
                records.append(content.decode("utf-8"))
    except (OSError, BadZipFile, KeyError) as error:
        raise ValueError(f"could not load the packaged source capture: {error}") from error
    return tuple(records)


def validate_run_id(run_id):
    if not re.fullmatch(r"[0-9a-f]{32}", run_id):
        raise ValueError("run_id 应为 32 位小写十六进制字符。")
    return run_id


def redact(value):
    if isinstance(value, dict):
        return {key: redact(item) for key, item in value.items()
                if key.lower() not in CONNECTION_FIELDS}
    if isinstance(value, list):
        return [redact(item) for item in value]
    if isinstance(value, str):
        for key in ("KERNALAGENT_API_KEY", "API_KEY"):
            if secret := os.getenv(key):
                value = value.replace(secret, "[已脱敏]")
        return re.sub(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+", "Bearer [已脱敏]", value)
    return value


def preview_plan(plan_key, budget=None):
    path = PLANS[plan_key]
    plan, digest = read_saved_plan(path)
    scenarios = []
    for scene in plan["scenarios"]:
        config, recorded = load_case(scene["config"], config_sha256=scene["config_sha256"])
        probe = scene.get("backend_probe", {}).get("backends", {})
        scenarios.append({"name": scene["name"], "baseline": plan["baseline"], "candidate": candidate_for(plan, scene),
                          "shape": list(config.shape), "dtype": config.dtype,
                          "key_shape": recorded.get("tensors", {}).get("k", {}).get("shape") if recorded else None,
                          "input": recorded["workload"]["model"] if recorded else "合成随机输入",
                          "input_sha256": scene["input_sha256"], "backends": probe})
    initial = sum(1 for scene in plan["scenarios"] for _ in initial_pairs(plan, scene))
    if budget is not None and (type(budget) is not int or budget < initial):
        raise ValueError(f"总预算至少需要 {initial} 对，当前为 {budget} 对。")
    return {"scenarios": scenarios, "initial": initial, "remaining": None if budget is None else budget - initial,
            "digest": digest, "plan_path": path}


def busy(path):
    try:
        with execution_lock(path):
            return False
    except RuntimeError:
        return True


class Workbench:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.jobs = self.root / ".jobs"

    def job_dir(self, run_id):
        return self.jobs / validate_run_id(run_id)

    def run_dir(self, run_id):
        return self.root / validate_run_id(run_id)

    def read_job(self, run_id):
        return load_object(self.job_dir(run_id) / "job.json")

    def history(self):
        return sorted((load_object(path) for path in self.jobs.glob("*/job.json")),
                      key=lambda value: value["submitted_at"], reverse=True)

    def submit(self, run_id, plan_key, goal, mode, budget):
        folder = self.job_dir(run_id)
        if (folder / "job.json").exists():
            return self.read_job(run_id)
        if not goal.strip() or mode not in MODES:
            raise ValueError("请提供实验目标及有效策略。")
        preview = preview_plan(plan_key, budget)
        return self._submit(folder, {"run_id": run_id, "plan_key": plan_key, "plan_digest": preview["digest"],
                                     "goal": goal.strip(), "mode": mode, "budget": budget, "initial": preview["initial"]})

    def submit_source(self, run_id, filename, source, inputs, entry, goal, mode=None, *, max_candidates=2, pair_budget=None,
                      model_proposal=False, holdouts=(), proposal_from=None, proposal_strategy="contextual", execution_feedback=False,
                      constraints=None, probes=3, assist=False, seed=71, generation="graph", search="static",
                      backend="eager", expected_calls=None, compile_budget=1):
        import json

        from .source_graph import VERSION
        from .source_rules import validate_source_filename
        from .source_runtime import validate_inputs
        from .source_replay import MAX_INPUT_SPEC
        from .source_search import search_limits

        folder = self.job_dir(run_id)
        if (folder / "job.json").exists():
            return self.read_job(run_id)
        validate_source_filename(filename)
        source_bytes, inputs_bytes = source.encode(), (inputs or "").encode()
        if len(source_bytes) > 128 * 1024 or len(inputs_bytes) > MAX_INPUT_SPEC:
            raise ValueError("source or input specification exceeds the size limit")
        if mode is None:
            mode = "rules"
        if mode not in MODES or not goal.strip():
            raise ValueError("provide a goal and a supported strategy")
        if redact(source) != source or redact(goal) != goal:
            raise ValueError("remove model credentials from the source and goal before submitting")
        source_hash = hashlib.sha256(source_bytes).hexdigest()
        inputs_hash = hashlib.sha256(inputs_bytes).hexdigest()
        from .source_inference import AUTO_SCHEDULE, resolve

        explicit = bool(entry)
        entry = resolve(source, entry).name if inputs is None or not entry else entry
        intake = None
        if inputs is None:
            if proposal_from or holdouts:
                raise ValueError("automatic inputs reserve selection and final; replay with --inputs")
            if not 1 <= probes <= 5 or not 0 <= seed < 2**63-3:
                raise ValueError("expected 1–5 probes and a nonnegative seed below 2**63-3")
            intake = {"version":2, "constraints":constraints if constraints is not None else {}, "probes":probes,
                      "assist":assist, "seed":seed,"entry_reason":"explicit" if explicit else "unique root or example"}
            parsed = AUTO_SCHEDULE
            holdouts = ["selection"]
        else:
            if constraints is not None or assist:
                raise ValueError("use constraints and assistance only without --inputs")
            parsed = validate_inputs(json.loads(inputs), source, entry)
            if "final" in parsed:
                if holdouts and list(holdouts)!=["selection"]:
                    raise ValueError("selection must remain private")
                holdouts=["selection"]
        if generation not in ("graph", "rules", "local"):
            raise ValueError("expected graph, rules or local generation")
        proposal = None
        if search not in ("static", "staged", "feedback"):
            raise ValueError("unknown search policy")
        if backend != "eager":
            if proposal_from or backend == "inductor" and model_proposal:
                raise ValueError("use auto for live proposals and eager for frozen proposal replay")
            if search == "static":
                search = "feedback"
        elif expected_calls is not None or compile_budget != 1:
            raise ValueError("execution budgets require --backend auto or inductor")
        if search != "static" and (proposal_from or not intake and "final" not in parsed):
            raise ValueError("staged search requires automatic inputs or visible, selection and final, without replay")
        if execution_feedback and not (search == "feedback" or search == "static" and model_proposal):
            raise ValueError("execution feedback requires a live model proposal or --search feedback")
        if model_proposal or proposal_from:
            frozen = None
            if proposal_from:
                from .source_proposals import visible_evidence
                from .source_task import verify_source_evidence

                verify_source_evidence(proposal_from)
                previous = load_object(proposal_from / "summary.json")
                if (not previous.get("proposal") or not previous["selected"] or previous["entry"] != entry or
                        previous["source_sha256"] != source_hash or previous["inputs_sha256"] != inputs_hash):
                    raise ValueError("replay requires a verified winning proposal with the same source, entry and inputs")
                choice = next(choice for choice in previous["choices"] if choice["candidate_id"] == previous["selected"])
                if not choice.get("proposal"):
                    raise ValueError("winning implementation was not a model proposal")
                holdouts = previous["proposal"]["holdouts"]
                proposal_strategy = previous["proposal"].get("strategy", "legacy")
                frozen = previous["proposal"]["frozen"]
                if not frozen:
                    profiles = load_object(proposal_from / "profile.json")["result"]
                    facts, _ = visible_evidence(profiles, previous["inputs"], holdouts)
                    frozen = {"run_id": previous["run_id"], "candidate_id": choice["candidate_id"], "proposal": choice["proposal"],
                              "facts": {ref: facts[ref] for ref in choice["proposal"]["fact_ids"]}}
                max_candidates = 1
            names = {case["name"] for case in parsed["scenarios"]}
            holdouts = set(holdouts)
            if not holdouts or not holdouts < names:
                raise ValueError("model proposals require a named holdout and at least one visible scenario")
            if execution_feedback and search == "static" and max_candidates not in (1, 2):
                raise ValueError("model proposal mode allows one initial proposal and at most one revision")
            proposal = {"holdouts": sorted(holdouts), "frozen": frozen, "filename": filename,
                        "strategy": proposal_strategy}
            if execution_feedback and search == "static":
                proposal["execution_feedback"] = True
        limits = search_limits(parsed, max_candidates, pair_budget)
        job = {"run_id": run_id, "kind": "source", "filename": filename, "entry": entry, "goal": goal.strip(),
               "mode": mode, "graph_version": VERSION, "search_version": 2, "quality_version": 1, "budget": limits["pair_budget"], "max_candidates": max_candidates,
               "pairs_per_candidate": limits["pairs_per_candidate"], "source_sha256": source_hash, "inputs_sha256": inputs_hash}
        if backend != "eager":
            from .source_backend import policy

            job["compiler"] = policy(backend, expected_calls, compile_budget)
        if search != "static":
            job.update(search=search, trace_feedback=execution_feedback)
        if not proposal_from:
            job["generation"] = generation + "-v1"
        if intake:
            job["intake"] = intake
            del job["inputs_sha256"]
        if proposal:
            job["proposal"] = proposal
        elif holdouts and not intake and "final" not in parsed:
            if not set(holdouts) < {case["name"] for case in parsed["scenarios"]}:
                raise ValueError("holdouts require named scenarios and at least one visible input")
            job["holdouts"] = sorted(set(holdouts))
        return self._submit(folder, job, source=source, inputs=inputs)

    def _submit(self, folder, job, *, source=None, inputs=None):
        run_id = job["run_id"]
        with execution_lock(folder / "dispatch.lock"):
            if (folder / "job.json").exists():
                return self.read_job(run_id)
            if self.run_dir(run_id).exists():
                raise ValueError("该 run_id 已被其他任务使用。")
            if source is not None:
                save_text(folder / "source.py", source)
                if inputs is not None:
                    save_text(folder / "inputs.json", inputs)
            job["submitted_at"] = time()
            return self._launch(folder, job, "start")

    def _launch(self, folder, job, action):
        attempt = uuid4().hex
        job = {**job, "attempt": attempt, "action": action, "worker": "queued", "queued_at": time(), "error": None}
        save_result(folder / "job.json", job)
        try:
            subprocess.Popen([sys.executable, "-m", "kernalagent.workbench_worker", str(self.root), job["run_id"], attempt],
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                             start_new_session=os.name != "nt")
        except OSError as error:
            job.update(worker="failed", error=redact(str(error)))
            save_result(folder / "job.json", job)
        return job

    def status(self, run_id):
        folder = self.job_dir(run_id)
        job = self.read_job(run_id)
        active = busy(folder / "worker.lock")
        queued = job["worker"] == "queued" and time() - job["queued_at"] < 15
        state = None
        directory = self.run_dir(run_id)
        if job.get("kind") == "source":
            return self.source_status(job, directory, active or queued)
        if directory.exists() and (self.root / "checkpoints.sqlite3").is_file():
            from .task import TaskRunner

            try:
                state = TaskRunner(self.root).status(run_id, details=True)
            except ValueError:
                if job["worker"] == "finished":
                    raise
        if state and state["status"] == "finished":
            status = "finished"
        elif active or queued:
            status = "running"
        elif state:
            status = "recoverable"
        else:
            status = "failed"
        committed = sum(1 for path in directory.glob("*/*/*/*/complete.json") if path.is_file())
        return redact({"job": job, "status": status, "task": state, "committed": committed})

    @staticmethod
    def source_status(job, directory, running):
        progress = load_object(directory / "progress.json") if (directory / "progress.json").is_file() else {}
        pattern = "trials/*/pairs/*.json" if job.get("search_version") == 2 else "pairs/*.json"
        committed = sum(1 for _ in directory.glob(pattern))
        if (directory / "summary.json").is_file():
            summary = load_object(directory / "summary.json")
            if "compiler" in summary:
                progress.update(compiler=summary["compiler"], deployment=summary.get("deployment"))
                if summary["contract"] >= 7:
                    from .source_backend import cost_notes

                    progress["deployment_notes"] = list(cost_notes(summary))
            if "freeze" in summary:
                from .source_graph_report import timeline

                progress.update(history=list(timeline(summary)), freeze=summary["freeze"], released=summary["released"],
                                remaining_budget=summary["remaining_budget"])
            if job.get("quality_version"):
                progress.update(reason=summary["reason"], stop=summary["stop"], recommended=summary["recommended"], selected=summary["selected"],
                                trials=[{k:t[k] for k in ("candidate_id","outcome","folder","score")} for t in summary["attempts"]],
                                quality={trial["candidate_id"]: {label: row["quality"]["status"]
                                         for label, row in trial["measurements"].items()} for trial in summary["attempts"]})
            status = "finished"
        elif running:
            status = "running"
        elif job["worker"] in ("invalid_input", "invalid_evidence"):
            status = "failed"
        elif progress or directory.exists():
            status = "recoverable"
        else:
            status = "failed"
        return redact({"job": job, "status": status, "task": progress, "committed": committed})

    def resume(self, run_id):
        folder = self.job_dir(run_id)
        with execution_lock(folder / "dispatch.lock"):
            current = self.status(run_id)
            if current["status"] == "recoverable":
                self._launch(folder, self.read_job(run_id), "resume")


def read_results(source, *, verified_bundle=False):
    check = verify_evidence(source) if verified_bundle else None
    summary = redact(load_object(source / "summary.json"))
    decisions = redact(load_object(source / "decisions.json"))
    return summary, decisions, check


def read_round(source, reference):
    path = (source / reference).resolve()
    if not path.is_relative_to(source.resolve()) or path.name != "complete.json":
        raise ValueError("配对记录路径无效。")
    record = load_object(path)
    runs = []
    for artifact in record["artifacts"]:
        raw_path = (path.parent / artifact["file"]).resolve()
        if not raw_path.is_relative_to(path.parent):
            raise ValueError("原始样本路径无效。")
        if sha256(raw_path) != artifact["sha256"]:
            raise ValueError(f"原始样本 SHA-256 不匹配。{artifact['file']}")
        runs.append(redact(load_object(raw_path)))
    return redact(record), runs


def zip_bundle(bundle, *, binary=()):
    output = io.BytesIO()
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        for path in sorted(bundle.rglob("*")):
            if not path.is_file():
                continue
            name = path.relative_to(bundle).as_posix()
            content = path.read_bytes()
            if name not in binary:
                text = content.decode("utf-8")
                if redact(text) != text:
                    raise ValueError("证据包含凭据或认证字段值，无法安全导出。")
            archive.writestr(name, content)
    return output.getvalue()


def export_zip(source, *, verified_bundle=False):
    with TemporaryDirectory(prefix="ka-") as temporary:
        bundle = source if verified_bundle else Path(temporary) / "b"
        if not verified_bundle:
            pack_evidence(source, bundle)
        verify_evidence(bundle)
        return zip_bundle(bundle)


def export_source_zip(source):
    from .source_task import verify_source_evidence

    names = {"original.py", "candidate.py", "patch.diff", "input-spec.json", "inputs.json", "summary.json", "report.md",
             "profile.json", "selection.json", "review.json", "plan.json", "final-review.json", "freeze.json", "probe.json", "process.json", "deployment.json", "execution.json", "seed.zip", "intake.json"}
    files = [path for path in source.iterdir() if path.name in names or path.match("check-*.json")]
    files.extend((source / "pairs").glob("*.json"))
    for trial in (source / "trials").glob("[0-9][0-9]"):
        files.extend(path for path in trial.iterdir() if path.name in {"candidate.py", "patch.diff", "choice.json", "attempt.json", "feedback.json", "trace.json", "screen.json"}
                     or path.match("check-*.json") or path.match("restart-*.json"))
        files.extend((trial / "pairs").glob("*.json"))
    with TemporaryDirectory(prefix="ka-") as temporary:
        bundle = Path(temporary)
        manifest = []
        for path in sorted(files):
            name = path.relative_to(source).as_posix()
            content = path.read_bytes()
            destination = bundle / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(content)
            manifest.append(f"{hashlib.sha256(content).hexdigest()}  {name}")
        save_text(bundle / "SHA256SUMS", "\n".join(manifest) + "\n")
        verify_source_evidence(bundle)
        return zip_bundle(bundle, binary=("seed.zip",))
