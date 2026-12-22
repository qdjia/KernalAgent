"""Replay the same frozen source attempts under different ordering policies."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from kernalagent.agent.decision import CallJournal
from kernalagent.benchmarking.experiment import load_object
from kernalagent.agent.model_api import ModelReply, model_settings
from kernalagent.benchmarking.pair import fingerprint
from kernalagent.analysis.execution import private_scenarios
from kernalagent.agent.search import podium, search, search_costs
from kernalagent.evidence.verify import open_source_evidence


class ScriptedOrdering:
    source = "scripted_oracle"

    def __init__(self, winner):
        self.winner = winner

    def complete(self, role, settings, prompt, payload):
        if role == "planner":
            legal = payload["candidates"]
            chosen = next((item for item in legal if item["id"] == self.winner), legal[0])
            reply = {"candidate_id": chosen["id"], "evidence": [chosen["top_hotspots"][0]["id"]]}
        else:
            reply = {"verdict": "accept", "evidence": [next(iter(payload["facts"]))]}
        return ModelReply(json.dumps(reply), {})


def evaluate_source(bundle, *, live_models=False):
    with open_source_evidence(bundle) as (folder, proof):
        frozen = load_object(folder / "summary.json")
        hidden = set(private_scenarios(load_object(folder / "plan.json")["result"]))
    if frozen.get("search_version") != 2:
        raise ValueError("source evaluation requires frozen attempts for at least two candidates")
    # Replay only rankable concrete edits, never unbound model request slots.
    eligible = [item for item in frozen["selection"]["eligible"] if "top_hotspots" in item]
    ids = {item["id"] for item in eligible}
    trials = {trial["candidate_id"]: trial for trial in frozen["attempts"] if trial["candidate_id"] in ids}
    if len(trials) < 2:
        raise ValueError("source ordering replay requires two measured rule or local candidates")
    ranked = podium(list(trials.values()))
    best = ranked[0]["candidate_id"] if ranked else None
    catalog = {**frozen["selection"], "eligible": [item for item in eligible if item["id"] in trials]}
    cases = [("one_candidate", 1, None), ("all_frozen_candidates", len(trials), None)]
    private = "final" in frozen["inputs"]
    cases.extend((f"prioritize_{item['name']}", 1, item["name"]) for item in frozen["inputs"]["scenarios"]
                 if item["name"] not in hidden)
    rows = []
    with TemporaryDirectory(prefix="ka-source-eval-") as temporary:
        root = Path(temporary)
        for label, attempts, priority in cases:
            if priority and ranked:
                expected = min(ranked, key=lambda row: (-row["measurements"][priority]["speedup"], row["candidate_id"]))["candidate_id"]
            else:
                expected = best
            goal = (f"Only one candidate can be measured. Prioritize lowering latency in {priority}. Use that scenario's hotspot first."
                    if priority else "Maximize the worst-scene speedup with correct output.")
            label_basis = (f"highest measured speedup in {priority} among frozen passing candidates" if priority else
                           "highest worst-scene speedup among frozen passing candidates")
            limits = {**frozen["limits"], "max_candidates": attempts,
                      "pair_budget": attempts * frozen["limits"]["pairs_per_candidate"]}
            for mode in ("rules", "planner", "adaptive"):
                started = perf_counter()
                journal = CallJournal(root / "models.sqlite3", f"{label}/{mode}")
                settings = model_settings(mode, planner_calls=attempts, reviewer_calls=1, timeout=35)
                settings.update(visible_only=private, holdouts=sorted(hidden))
                backend = None if live_models else ScriptedOrdering(expected)
                if not live_models:
                    settings.update(planner_model="scripted-frozen-winner", reviewer_model="scripted-accept")
                result = search(root / label / mode, catalog, limits, settings, goal,
                                fingerprint([frozen["run_id"], label, mode]), journal,
                                lambda _folder, item, _update: trials[item["id"]], lambda *_: None, backend=backend)
                selected = result["selected"]
                first = result["choices"][0]["candidate_id"] if result["choices"] else None
                costs = search_costs(result["attempts"], result["choices"], result["review"])
                rows.append({"case": label, "policy": mode, "goal": goal, "label_basis": label_basis,
                             "max_candidates": attempts, "pair_budget": limits["pair_budget"],
                             "expected": expected, "first": first, "first_hit": first == expected, "selected": selected,
                             "final_hit": selected == expected, "worst_scene_speedup": trials[selected]["score"] if selected else None,
                             "correctness_failures": sum(item["outcome"] == "correctness_failed" for item in result["attempts"]),
                             "attempt_order": [item["candidate_id"] for item in result["attempts"]], "decisions": result["choices"],
                             "review": result["review"], "costs": costs, "replay_elapsed_ms": (perf_counter() - started) * 1000})
    return {"measurement_source": "frozen_cuda_pairs", "decision_source": "real_api" if live_models else "scripted_oracle",
            "reference": proof,
            "gpu_measurements_executed": 0, "rows": rows}
