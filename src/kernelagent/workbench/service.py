"""Local workbench services shared by Streamlit and its worker process."""

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from time import time
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

from kernelagent import REPO
from kernelagent.evidence.archive import redact
from kernelagent.benchmarking.experiment import load_case, load_object, save_result, save_text
from kernelagent.agent.model_api import MODES
from kernelagent.benchmarking.pair import execution_lock
from kernelagent.evidence.portfolio import sha256, verify_evidence
from kernelagent.benchmarking.rounds import candidate_for, initial_pairs, read_saved_plan

PLANS = {"attention": REPO / "portfolio/attention/plan.json", "softmax": REPO / "portfolio/live/plan.json"}
DEMO = REPO / "portfolio/attention"
SOURCE_DEMOS = {
    "逐元素链 · Inductor 部署验证": ("chain", REPO / "portfolio/compiled-chain/evidence.zip"),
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
    from kernelagent.capture.replay import MAX_INPUT_SPEC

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
    def __init__(self, root, *, wait=False):
        self.root = Path(root).resolve()
        self.jobs = self.root / ".jobs"
        self.wait = wait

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
                      backend="eager", expected_calls=None, compile_budget=None, kernel_search=None, calibrate=False, agent=None):
        from kernelagent.analysis.graph import VERSION
        from kernelagent.optimization.rules import validate_source_filename
        from kernelagent.runtime.inputs import validate_inputs
        from kernelagent.capture.replay import MAX_INPUT_SPEC
        from kernelagent.agent.search import search_budget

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
        from kernelagent.analysis.inference import AUTO_SCHEDULE, resolve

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
        if calibrate and backend != "triton":
            raise ValueError("timing calibration requires --backend triton")
        if agent:
            from kernelagent.agent.model_api import model_settings

            if (agent not in ("planner", "feedback") or backend not in ("auto", "triton")
                    or mode != "rules" or model_proposal or proposal_from or assist):
                raise ValueError("--agent requires auto/triton and separate authorization from other model modes")
            agent = dict(strategy=agent, model=model_settings("planner")["planner_model"])
            if not agent["model"]:
                raise ValueError("--agent requires a configured planner model (MODEL)")
        if backend in ("auto", "triton"):
            kernel_search = kernel_search or "single"
        if kernel_search and backend not in ("auto", "triton"):
            raise ValueError("kernel search requires --backend auto or triton")
        if backend != "eager":
            if proposal_from or backend in ("inductor", "triton") and model_proposal:
                raise ValueError("use auto for live proposals and eager for frozen proposal replay")
            if search == "static":
                search = "feedback"
        elif expected_calls is not None or compile_budget not in (None, 1):
            raise ValueError("execution budgets require --backend auto, inductor or triton")
        if search != "static" and (proposal_from or not intake and "final" not in parsed):
            raise ValueError("staged search requires automatic inputs or visible, selection and final, without replay")
        if execution_feedback and not (search == "feedback" or search == "static" and model_proposal):
            raise ValueError("execution feedback requires a live model proposal or --search feedback")
        if model_proposal or proposal_from:
            frozen = None
            if proposal_from:
                from kernelagent.optimization.proposals import visible_evidence
                from kernelagent.evidence.verify import open_source_evidence

                with open_source_evidence(proposal_from) as (bundle, _):
                    previous = load_object(bundle / "summary.json")
                    profiles = load_object(bundle / "profile.json")["result"]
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
        limits, compile_budget, warning = search_budget(parsed, max_candidates, pair_budget, compile_budget, kernel_search)
        job = {"run_id": run_id, "kind": "source", "filename": filename, "entry": entry, "goal": goal.strip(),
               "mode": mode, "graph_version": VERSION, "search_version": 2, "quality_version": 1, "budget": limits["pair_budget"], "max_candidates": max_candidates,
               "pairs_per_candidate": limits["pairs_per_candidate"], "source_sha256": source_hash, "inputs_sha256": inputs_hash}
        if backend != "eager":
            from kernelagent.runtime.inductor import POLICY_VERSION, policy

            version = POLICY_VERSION if kernel_search else 4
            job["compiler"] = policy(backend, expected_calls, compile_budget, version=version,
                                     kernel_search=kernel_search, calibrate=calibrate)
            if warning:
                job["budget_warning"] = warning
        if search != "static":
            job.update(search=search, trace_feedback=execution_feedback)
        if agent:
            job["agent"] = agent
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
            launch = subprocess.run if self.wait else subprocess.Popen
            launch([sys.executable, "-m", "kernelagent.workbench.worker", str(self.root), job["run_id"], attempt],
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
            from kernelagent.agent.task import TaskRunner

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
        if job.get("search_version") == 2:
            committed += sum(1 for _ in directory.glob("pairs/direct-*.json"))
        packed = directory / "evidence.zip"
        if packed.is_file() or (not running and (directory / "summary.json").is_file()):
            if packed.is_file():
                from kernelagent.evidence.verify import open_source_evidence

                try:
                    with open_source_evidence(packed) as (bundle, proof):
                        if proof["run_id"] != job["run_id"]:
                            raise ValueError("archive belongs to another run")
                        summary = load_object(bundle / "summary.json")
                        committed = proof["pairs"]
                except ValueError as exc:
                    job = dict(job, worker="invalid_evidence", error=f"归档核验失败，保留原件并检查备份。{exc}")
                    return redact(dict(job=job, status="failed", task={}, committed=0))
            else:
                summary = load_object(directory / "summary.json")
            if "compiler" in summary:
                if "agent_decisions" in summary:
                    progress.update(agent_decisions=summary["agent_decisions"], reused_turns=summary["reused_turns"])
                progress.update(compiler=summary["compiler"], deployment=summary.get("deployment"))
                if summary["contract"] >= 7:
                    from kernelagent.evidence.report import cost_notes

                    progress["deployment_notes"] = list(cost_notes(summary))
                if summary["contract"] >= 12:
                    progress.update(frozen_winner=summary["frozen_winner"], kernel_trials=[
                        dict(candidate_id=f["candidate_id"], block=f["block"], visible=f.get("timing"),
                             passed=f["check"]["passed"]) for f in summary["feedback"] if "block" in f])
            if "freeze" in summary:
                from kernelagent.analysis.graph_report import timeline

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
