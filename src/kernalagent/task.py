import re
import sqlite3
from contextlib import closing, contextmanager
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypedDict
from uuid import uuid4

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from .experiment import load_object, save_result
from .pair import PairSpec, execution_lock, measure_pair, read_completed_pair, spec_document
from .rounds import (
    initial_pairs, load_plan, make_pair_spec, read_saved_plan, save_plan,
    summarize_scenario, validate_plan, write_experiment_outputs,
)

INCONCLUSIVE = "当前数据不足以确认收益"


class NextAction(TypedDict):
    action_id: str
    kind: Literal["benchmark_pair", "finish"]
    parameters: dict
    rationale: str
    evidence: list[str]


@dataclass(frozen=True)
class DecisionContext:
    goal: str
    remaining_budget: int
    assessments: dict
    eligible: tuple[NextAction, ...]


def rule_policy(context: DecisionContext) -> NextAction:
    return context.eligible[0]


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


def benchmark_action(spec: PairSpec, output: Path, rationale: str, evidence: list[str]) -> NextAction:
    return {
        "action_id": spec.pair_id, "kind": "benchmark_pair", "parameters": spec_document(spec, output),
        "rationale": rationale, "evidence": evidence,
    }


def task_path(root: Path, run_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", run_id):
        raise ValueError("run_id must be 32 lowercase hexadecimal characters")
    return root / run_id


def graph_config(run_id: str, budget: int = 0) -> dict:
    return {"configurable": {"thread_id": run_id}, "recursion_limit": max(25, 3 * budget + 10)}


class TaskRunner:
    def __init__(self, root: Path, *, pair_runner=measure_pair, policy=rule_policy, source="local_gpu", gpu_lock=None):
        self.root = root.resolve()
        self.database = self.root / "checkpoints.sqlite3"
        self.pair_runner = pair_runner
        self.policy = policy
        self.source = source
        # The lock is shared by this account's tasks even when their SQLite roots differ.
        self.gpu_lock = gpu_lock or Path.home() / ".kernalagent" / "gpu-benchmark.lock"

    @contextmanager
    def checkpoint(self):
        with closing(sqlite3.connect(self.database, check_same_thread=False, timeout=15)) as connection:
            yield SqliteSaver(connection, serde=JsonPlusSerializer(allowed_msgpack_modules=[]))

    def start(self, path: Path, goal: str, budget: int, *, run_id: str | None = None) -> dict:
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

    def status(self, run_id: str) -> dict:
        self.existing_output(run_id)
        with self.checkpoint() as saver:
            return self.describe(self.snapshot(run_id, saver))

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
            followups = []
            for scenario in plan["scenarios"]:
                comparisons = state["assessments"][scenario["name"]]
                for baseline, assessment in comparisons.items():
                    if assessment["verdict"] != INCONCLUSIVE:
                        continue
                    spec = make_pair_spec(plan, scenario, "ab", baseline, assessment["rounds"] + 1)
                    references = [ref for ref in evidence if ref.startswith(f"{scenario['name']}/")]
                    followups.append(benchmark_action(spec, output, "现有 A/B 结论不明确，追加一轮交替顺序的对照。", references))
            if followups and remaining:
                eligible = sorted(followups, key=lambda action: action["parameters"]["round_number"])
            else:
                reason = "budget_exhausted" if followups else "evidence_sufficient"
                eligible = [{
                    "action_id": f"{state['run_id']}/finish", "kind": "finish", "parameters": {"stop_reason": reason},
                    "rationale": "配对预算已耗尽。" if followups else "各对照组已达到现有判定规则的证据要求。",
                    "evidence": evidence,
                }]
        action = self.policy(DecisionContext(state["goal"], remaining, deepcopy(state["assessments"]), tuple(deepcopy(eligible))))
        valid = next((item for item in eligible if item["action_id"] == action["action_id"]), None)
        references = {item["completion"] for item in verified.values()}
        if (valid is None or (action["kind"], action["parameters"]) != (valid["kind"], valid["parameters"])
            or not action["rationale"].strip() or not set(action["evidence"]) <= references):
            raise ValueError("decision returned an invalid action or evidence reference")
        if action["kind"] == "benchmark_pair" and remaining <= 0:
            raise ValueError("no remaining pair budget")
        return {"pending": action, "decisions": [*state["decisions"], action]}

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
        assessments = {
            scene["name"]: {
                name: {**comparison, "rounds": len(scene["ab"][name])}
                for name, comparison in scene["comparisons"].items()
            }
            for scene in self.measurements(state, plan, output)
        }
        verdicts = {item["verdict"] for scene in assessments.values() for item in scene.values()}
        verdict = INCONCLUSIVE if INCONCLUSIVE in verdicts else (
            next(iter(verdicts)) if len(verdicts) == 1 else "各场景或对照组的结论不同"
        )
        return {"assessments": assessments, "verdict": verdict}

    def report(self, state: TaskState, plan: dict, output: Path) -> dict:
        reason = state["pending"]["parameters"]["stop_reason"]
        label = "预算耗尽" if reason == "budget_exhausted" else "证据已足够"
        source = "本机 GPU 实测" if state["source"] == "local_gpu" else "测试证据"
        save_result(output / "decisions.json", {
            "run_id": state["run_id"], "source": state["source"], "decisions": state["decisions"],
        })
        write_experiment_outputs(plan, self.measurements(state, plan, output), output, intro=[
            f"任务目标为 {state['goal']}。", f"数据来源为{source} (`{state['source']}`)。",
            f"已用配对预算 {state['used_budget']} / {state['budget']}，因{label}停止。",
            f"**{state['verdict']}**。 [决策记录](decisions.json)", "",
        ], extra={"task": {
            "goal": state["goal"], "source": state["source"], "budget": state["budget"],
            "used_budget": state["used_budget"], "verdict": state["verdict"], "stop_reason": reason,
        }})
        return {"pending": None, "stop_reason": reason, "report": "report.md"}
