import re
import sqlite3
from contextlib import closing, contextmanager
from copy import deepcopy
from pathlib import Path
from time import time
from typing import TypedDict
from uuid import uuid4

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from kernalagent.agent.decision import CallJournal, DecisionContext, INCONCLUSIVE, NextAction, call_metrics, decide, recommendations, rule_policy
from kernalagent.benchmarking.experiment import load_object, save_result
from kernalagent.agent.facts import fact_table
from kernalagent.agent.model_api import ChatBackend, model_settings
from kernalagent.benchmarking.pair import PairSpec, execution_lock, measure_pair, read_completed_pair, spec_document
from kernalagent.benchmarking.rounds import (
    candidate_for, initial_pairs, load_plan, make_pair_spec, read_saved_plan, save_plan,
    summarize_scenario, validate_plan, write_experiment_outputs,
)

class TaskState(TypedDict):
    run_id: str
    goal: str
    source: str
    plan: str
    plan_sha256: str
    initial_actions: list[NextAction]
    decisions: list[NextAction]
    pending: NextAction | None
    verified: dict[str, dict]
    conditions: dict[str, dict]
    budget: int
    used_budget: int
    assessments: dict
    verdict: str | None
    stop_reason: str | None
    report: str | None
    model_settings: dict
    decision_audit: list[dict]
    evidence: dict
    started_at: float


def benchmark_action(spec: PairSpec, output: Path, rationale: str, evidence: list[str]) -> NextAction:
    return {
        "action_id": spec.pair_id, "kind": "benchmark_pair", "parameters": spec_document(spec, output),
        "rationale": rationale, "evidence": evidence,
    }


def decision_actions(plan, output, assessments, evidence, remaining):
    followups = []
    blocked = False
    for scenario in plan["scenarios"]:
        for baseline, assessment in assessments[scenario["name"]].items():
            if assessment["verdict"] != INCONCLUSIVE:
                continue
            if "quality" in assessment and assessment["quality"]["status"] != "stable":
                blocked = True
                continue
            spec = make_pair_spec(plan, scenario, "ab", baseline, assessment["rounds"] + 1)
            references = [ref for ref in evidence if ref.startswith(f"{scenario['name']}/")]
            followups.append(benchmark_action(spec, output, "现有 A/B 结论不明确，追加一轮交替顺序的对照。", references))
    eligible = sorted(followups, key=lambda action: action["parameters"]["round_number"]) if remaining else []
    reason = "early_uncertainty" if eligible else ("budget_exhausted" if followups else "evidence_sufficient")
    if blocked and not followups:
        reason = "measurement_unreliable"
    eligible.append({
        "action_id": f"{plan['run_id']}/finish", "kind": "finish", "parameters": {"stop_reason": reason},
        "rationale": {"measurement_unreliable": "同实现漂移或样本不足，停止补测。", "early_uncertainty": "保留不确定结论并停止。", "budget_exhausted": "配对预算已耗尽。",
                      "evidence_sufficient": "各对照组已达到现有判定规则的证据要求。"}[reason],
        "evidence": evidence,
    })
    return eligible


def summarize_assessments(measurements, candidate):
    return {scene["name"]: {name: {**row, "candidate": scene.get("candidate", candidate), "rounds": len(scene["ab"][name])}
                            for name, row in scene["comparisons"].items()} for scene in measurements}


def backend_context(plan):
    return {scene["name"]: {"candidate": candidate_for(plan, scene),
                            "supported": {name: row["actual_backend"] for name, row in scene["backend_probe"]["backends"].items()
                                          if row["supported"]},
                            "unavailable": [name for name, row in scene["backend_probe"]["backends"].items()
                                            if not row["supported"]]}
            for scene in plan["scenarios"] if "backend_probe" in scene}


def task_path(root: Path, run_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", run_id):
        raise ValueError("run_id must be 32 lowercase hexadecimal characters")
    return root / run_id


def graph_config(run_id: str, budget: int = 0) -> dict:
    return {"configurable": {"thread_id": run_id}, "recursion_limit": max(25, 3 * budget + 10)}


class TaskRunner:
    def __init__(self, root: Path, *, pair_runner=measure_pair, policy=rule_policy, source="local_gpu", gpu_lock=None, backend=None):
        self.root = root.resolve()
        self.database = self.root / "checkpoints.sqlite3"
        self.pair_runner = pair_runner
        self.policy = policy
        self.source = source
        self.backend = backend if backend is not None else ChatBackend()
        # The lock is shared by this account's tasks even when their SQLite roots differ.
        self.gpu_lock = gpu_lock or Path.home() / ".kernalagent" / "gpu-benchmark.lock"

    @contextmanager
    def checkpoint(self):
        with closing(sqlite3.connect(self.database, check_same_thread=False, timeout=15)) as connection:
            yield SqliteSaver(connection, serde=JsonPlusSerializer(allowed_msgpack_modules=[]))

    def start(self, path: Path, goal: str, budget: int, *, run_id: str | None = None, settings=None) -> dict:
        run_id = run_id or uuid4().hex
        output = task_path(self.root, run_id)
        if not goal.strip():
            raise ValueError("task goal must not be empty")
        plan = {**validate_plan(load_plan(path, profile=False), path.parent), "run_id": run_id}
        initial_count = sum(len(list(initial_pairs(plan, scenario))) for scenario in plan["scenarios"])
        if type(budget) is not int or budget < initial_count:
            raise ValueError(f"budget must cover the {initial_count} initial pairs")
        output.mkdir(parents=True, exist_ok=False)
        with execution_lock(output / "experiment.lock"), self.checkpoint() as saver:
            save_plan(plan, output)
            state: TaskState = {
                "run_id": run_id, "goal": goal, "source": self.source, "plan": "plan.json",
                "plan_sha256": load_object(output / "plan.json")["plan_sha256"],
                "initial_actions": [], "decisions": [], "pending": None, "verified": {}, "conditions": {},
                "budget": budget, "used_budget": 0, "assessments": {}, "verdict": None,
                "stop_reason": None, "report": None,
                "model_settings": settings if settings is not None else model_settings(),
                "decision_audit": [], "evidence": {}, "started_at": time(),
            }
            graph = self.build(saver, plan, output)
            config = graph_config(run_id, budget)
            graph.invoke(state, config, durability="sync")
            return self.describe(graph.get_state(config))

    def snapshot(self, run_id: str, saver):
        graph = self.build(saver)
        snapshot = graph.get_state(graph_config(run_id))
        if not snapshot.values:
            raise ValueError(f"no task checkpoint for run_id {run_id} in {self.database}")
        return snapshot

    def existing_output(self, run_id: str) -> Path:
        output = task_path(self.root, run_id)
        if not output.is_dir() or not self.database.is_file():
            raise ValueError(f"no task {run_id} in {self.root}")
        return output

    def status(self, run_id: str, *, details=False) -> dict:
        self.existing_output(run_id)
        with self.checkpoint() as saver:
            snapshot = self.snapshot(run_id, saver)
            status = self.describe(snapshot)
            if details:
                status.update(decisions=snapshot.values.get("decisions", []), audit=snapshot.values.get("decision_audit", []),
                              verified=snapshot.values.get("verified", {}))
            return status

    def resume(self, run_id: str) -> dict:
        output = self.existing_output(run_id)
        with execution_lock(output / "experiment.lock"), self.checkpoint() as saver:
            snapshot = self.snapshot(run_id, saver)
            state = snapshot.values
            plan, digest = read_saved_plan(output / "plan.json")
            if plan["run_id"] != run_id or digest != state["plan_sha256"]:
                raise ValueError(f"{output}: sealed plan differs from the task checkpoint. Start a new task")
            if state["source"] != self.source:
                raise ValueError(f"task requires measurement source {state['source']!r}, got {self.source!r}")
            if snapshot.next:
                graph = self.build(saver, plan, output)
                config = graph_config(run_id, state["budget"])
                graph.invoke(None, config, durability="sync")
                snapshot = graph.get_state(config)
            return self.describe(snapshot)

    def describe(self, snapshot) -> dict:
        state = snapshot.values
        return {
            "run_id": state["run_id"], "goal": state["goal"], "source": state["source"],
            "status": "finished" if not snapshot.next and state["report"] else "in_progress",
            "next_nodes": list(snapshot.next), "completed_pairs": len(state["verified"]),
            "initial_pairs": len(state["initial_actions"]),
            "remaining_budget": state["budget"] - state["used_budget"], "used_budget": state["used_budget"],
            "pending_action": state["pending"], "last_decision": state["decisions"][-1] if state["decisions"] else None,
            "verdict": state["verdict"], "stop_reason": state["stop_reason"], "report": state["report"],
            "plan": state["plan"], "database": str(self.database),
            "mode": state.get("model_settings", {}).get("mode", "rules"),
            "last_audit": state.get("decision_audit", [None])[-1] if state.get("decision_audit") else None,
        }

    def build(self, saver, plan=None, output=None):
        workflow = StateGraph(TaskState)
        workflow.add_node("plan", lambda state: self.plan_task(plan, output))
        workflow.add_node("decide", lambda state: self.decide(state, plan, output))
        workflow.add_node("execute_pair", lambda state: self.execute_pair(state, plan, output))
        workflow.add_node("evaluate", lambda state: self.evaluate(state, plan, output))
        workflow.add_node("report", lambda state: self.report(state, plan, output))
        workflow.add_edge(START, "plan")
        workflow.add_edge("plan", "decide")
        workflow.add_conditional_edges("decide", lambda state: state["pending"]["kind"], {
            "benchmark_pair": "execute_pair", "finish": "report",
        })
        workflow.add_edge("execute_pair", "evaluate")
        workflow.add_edge("evaluate", "decide")
        workflow.add_edge("report", END)
        return workflow.compile(checkpointer=saver)

    def plan_task(self, plan: dict, output: Path) -> dict:
        return {"initial_actions": [
            benchmark_action(spec, output, "执行封存计划中的初始轮次。", [])
            for scenario in plan["scenarios"] for spec in initial_pairs(plan, scenario)
        ]}

    def decide(self, state: TaskState, plan: dict, output: Path) -> dict:
        verified = state["verified"]
        remaining = state["budget"] - state["used_budget"]
        initial = next((action for action in state["initial_actions"] if action["action_id"] not in verified), None)
        if initial:
            eligible = [initial]
        else:
            evidence = [reference["completion"] for reference in verified.values()]
            eligible = decision_actions(plan, output, state["assessments"], evidence, remaining)
        assessments = deepcopy(state["assessments"])
        for group in assessments.values():
            for row in group.values():
                row.setdefault("candidate", plan["candidate"])
        evidence_index = state.get("evidence") or (self.evidence_index(self.measurements(state, plan, output), output)
                                                  if assessments else {})
        context = DecisionContext(state["goal"], remaining, assessments,
                                  tuple(deepcopy(eligible)), deepcopy(evidence_index), backend_context(plan))
        turn = len(state["decisions"]) + 1
        action, audit = decide(context, state.get("model_settings") or model_settings(), self.backend,
                               CallJournal(self.database, state["run_id"]), turn,
                               default=self.policy(context) if len(eligible) > 1 else eligible[0])
        valid = next((item for item in eligible if item["action_id"] == action["action_id"]), None)
        references = {item["completion"] for item in verified.values()}
        if (valid is None or (action["kind"], action["parameters"]) != (valid["kind"], valid["parameters"])
            or not action["rationale"].strip() or not set(action["evidence"]) <= references):
            raise ValueError("decision returned an invalid action or evidence reference")
        if action["kind"] == "benchmark_pair" and remaining <= 0:
            raise ValueError("no remaining pair budget")
        return {"pending": action, "decisions": [*state["decisions"], action], "decision_audit": [
            *state.get("decision_audit", []), {"turn": turn, "action_id": action["action_id"], **audit},
        ]}

    def spec(self, action: NextAction, plan: dict, output: Path) -> PairSpec:
        parameters = action["parameters"]
        scenario = next(scene for scene in plan["scenarios"] if scene["name"] == parameters["scenario"])
        spec = make_pair_spec(plan, scenario, parameters["phase"], parameters["comparison"], parameters["round_number"])
        if action["action_id"] != spec.pair_id or parameters != spec_document(spec, output):
            raise ValueError("action differs from the sealed plan or its derived pair spec")
        return spec

    def reference(self, pair: dict, output: Path, disposition: str) -> dict:
        return {
            "completion": pair["completion"].relative_to(output).as_posix(), "attempt": pair["attempt"],
            "artifact_hashes": [run["sha256"] for run in pair["runs"]], "disposition": disposition,
        }

    def execute_pair(self, state: TaskState, plan: dict, output: Path) -> dict:
        action = state["pending"]
        spec = self.spec(action, plan, output)
        if spec.pair_id in state["verified"]:
            return {"pending": None}
        with execution_lock(self.gpu_lock):
            pair = self.pair_runner(spec, output, expected_conditions=state["conditions"].get(spec.scenario))
        verified = {**state["verified"], spec.pair_id: self.reference(pair, output, pair["disposition"])}
        return {
            "pending": None, "verified": verified, "used_budget": len(verified),
            "conditions": {**state["conditions"], spec.scenario: pair["conditions"]},
        }

    def measurements(self, state: TaskState, plan: dict, output: Path) -> list[dict]:
        grouped = {scenario["name"]: [] for scenario in plan["scenarios"]}
        actions = {action["action_id"]: action for action in state["decisions"]}
        for action_id, reference in state["verified"].items():
            spec = self.spec(actions[action_id], plan, output)
            pair = read_completed_pair(spec, output)
            if self.reference(pair, output, reference["disposition"]) != reference:
                raise ValueError(f"{spec.pair_id}: committed evidence differs from the checkpoint")
            grouped[spec.scenario].append((spec, {**pair, "disposition": reference["disposition"]}))
        return [summarize_scenario(plan, scenario, grouped[scenario["name"]]) for scenario in plan["scenarios"]]

    def evaluate(self, state: TaskState, plan: dict, output: Path) -> dict:
        if len(state["verified"]) < len(state["initial_actions"]):
            return {}
        measurements = self.measurements(state, plan, output)
        assessments = summarize_assessments(measurements, plan["candidate"])
        verdicts = {item["verdict"] for scene in assessments.values() for item in scene.values()}
        verdict = INCONCLUSIVE if INCONCLUSIVE in verdicts else (
            next(iter(verdicts)) if len(verdicts) == 1 else "各场景或对照组的结论不同"
        )
        return {"assessments": assessments, "verdict": verdict, "evidence": self.evidence_index(measurements, output)}

    @staticmethod
    def evidence_index(measurements: list[dict], output: Path) -> dict:
        evidence = {}
        for scene in measurements:
            for phase in ("aa", "ab"):
                for comparison, pairs in scene[phase].items():
                    for number, pair in enumerate(pairs, 1):
                        ref = pair["completion"].relative_to(output).as_posix()
                        evidence[ref] = {
                            "scenario": scene["name"], "shape": scene["shape"], "phase": phase,
                            "comparison": comparison, "round_number": number, "order": pair["order"],
                            "medians_ms": [run["median_ms"] for run in pair["runs"]], "delta_ms": pair["delta_ms"],
                            "timing_method": pair["timing_method"], "calls_per_sample": pair["calls_per_sample"],
                            "correctness_passed": all(run["correctness"]["passed"] for run in pair["runs"]),
                        }
        return evidence

    def report(self, state: TaskState, plan: dict, output: Path) -> dict:
        reason = state["pending"]["parameters"]["stop_reason"]
        label = {"measurement_unreliable": "测量质量不足", "budget_exhausted": "预算耗尽", "evidence_sufficient": "证据已足够",
                 "early_uncertainty": "保留不确定结论"}[reason]
        source = "本机 GPU 实测" if state["source"] == "local_gpu" else "测试证据"
        measures = self.measurements(state, plan, output)
        audit = state.get("decision_audit", [])
        withheld = audit[-1]["withheld"] if audit else []
        verdict = INCONCLUSIVE if withheld else state["verdict"]
        evidence = state.get("evidence") or self.evidence_index(measures, output)
        final_facts = fact_table(summarize_assessments(measures, plan["candidate"]), evidence, state["budget"] - state["used_budget"])
        conclusions = recommendations(state["assessments"], evidence, withheld, backend_context(plan))
        for scene in measures:
            for baseline, comparison in scene["comparisons"].items():
                comparison["statistical_verdict"] = comparison["verdict"]
                comparison["verdict"] = conclusions[scene["name"]][baseline]["verdict"]
        calls = [call for decision in audit for call in decision["calls"]]
        metrics = {
            **call_metrics(calls),
            "roles": {role: call_metrics([call for call in calls if call["role"] == role]) for role in ("planner", "reviewer")},
            "extra_pairs": state["used_budget"] - len(state["initial_actions"]),
            "timed_gpu_ms": sum(run["timed_gpu_ms"] for scene in measures for phase in ("aa", "ab")
                                for pairs in scene[phase].values() for pair in pairs for run in pair["runs"]),
            "wall_ms": (time() - state["started_at"]) * 1000 if state.get("started_at") else None,
        }
        save_result(output / "decisions.json", {
            "run_id": state["run_id"], "source": state["source"], "decisions": state["decisions"],
            "audit": audit, "models": state.get("model_settings", {}), "recommendations": conclusions, "facts": final_facts,
        })
        write_experiment_outputs(plan, measures, output, intro=[
            f"任务目标为 {state['goal']}。", f"数据来源为{source} (`{state['source']}`)。",
            f"已用配对预算 {state['used_budget']} / {state['budget']}，因{label}停止。",
            f"模型调用 {metrics['model_calls']} 次，补测 {metrics['extra_pairs']} 对。",
            f"**{verdict}**。 [决策记录](decisions.json)", "",
        ], extra={"task": {
            "goal": state["goal"], "source": state["source"], "budget": state["budget"],
            "mode": state.get("model_settings", {}).get("mode", "rules"), "recommendations": conclusions,
            "used_budget": state["used_budget"], "verdict": verdict, "stop_reason": reason, "metrics": metrics,
        }})
        return {"pending": None, "stop_reason": reason, "report": "report.md", "verdict": verdict}
