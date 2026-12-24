"""Read verified, frozen experiments. Differences from Local are paired observations, not causal estimates."""
from collections import Counter, defaultdict
from statistics import geometric_mean, mean

from kernelagent.benchmarking.pair import fingerprint
from kernelagent.runtime.inductor import failure_outcome

SCENES = {"visible", "selection"}


def space(s):
    # Ignore profiler durations and ranking. Include implementation, schedule and eligibility.
    eligible = s["selection"]["eligible"]
    catalog = {r["id"]: [r.get(k) for k in ("implementation", "strategy", "source_sha256", "program")]
               for r in eligible}
    return fingerprint([s["contract"], s["runtime"], s["source_sha256"], s["inputs"], s["limits"],
                        s["compiler"]["policy"], s["selection"]["compiler"]["backends"], catalog])


def trial_record(t, count, issues):
    checks, timings = t["correctness"], t["measurements"]
    complete = checks.keys() == SCENES and all(c["passed"] for c in checks.values())
    measured = timings.keys() == SCENES
    stable = measured and ("direct" not in t or t["direct"].get("quality", {}).get("status") == "stable")
    for scene, row in timings.items():
        ok = row["quality"]["status"] == "stable"
        stable = stable and ok
        count[scene + "_measured"] += 1
        count[scene + "_stable"] += ok
        for issue in row["quality"]["issues"]:
            kind = issue["kind"]
            source = issue["source"][0]
            phase = "batch" if kind == "batch" else "ab" if "-ab-" in source else "aa"
            issues[f"{scene}/{phase}/{kind}"] += 1
        count["threshold_at_least_faster_latency"] += row["threshold_ms"] >= min(row["baseline_ms"], row["candidate_ms"])
    outcome = t["outcome"]
    for check in checks.values():
        info = check.get("execution", {})
        if "empty_trace_ms" in info:
            count["rechecks"] += 1
            count["empty_trace_ms"] += info["empty_trace_ms"]
        if outcome == "correctness_failed" and not check["passed"]:
            outcome = failure_outcome(check["kind"])
    count.update(trials=1, correct=int(complete), measured=int(measured), stable=int(stable))
    return dict(id=t["candidate_id"], outcome=outcome, correct=complete, stable=stable,
                checks={k: c.get("kind", "passed") for k, c in checks.items()},
                ratios={k: r["speedup"] for k, r in timings.items()})


def action_record(s, decision, count, failures):
    a = decision["audit"]
    i = a["turn"] - 1
    valid = a["status"] == "validated"
    selected = decision["selected"]
    stop = selected == "stop"
    trials = s["attempts"]
    # A stop can still leave a winner for private screening. Inspect the Visible freeze.
    if stop:
        applied = s["freeze"]["stop"] == "agent_stop" and len(trials) == i
    else:
        applied = i < len(trials) and trials[i]["candidate_id"] == s["choices"][i]["candidate_id"] == selected
    adopted = valid and applied
    changed = adopted and selected != decision["default"]
    executed = adopted and not stop and "visible" in trials[i]["measurements"]
    revision = executed and s["feedback"][i]["strategy"] == "change_block"
    count.update(returned=int(a["returned"]), validated=int(valid), adopted=int(adopted), changed=int(changed),
                 executed=int(executed), feedback_trials=int(executed and i == 1), revisions=int(revision),
                 changed_trials=int(changed and executed), stops=int(adopted and stop))
    if not valid:
        failures[a["reason"]] += 1
    if a["attempted"] and "total_tokens" not in a["usage"]:
        count["unknown_total_tokens"] += 1
    return dict(turn=a["turn"], status=a["status"], default=decision["default"], selected=selected,
                adopted=adopted, executed=executed, changed=changed, revision=revision,
                reason=a.get("reason") or decision.get("trigger"), wait_ms=a["elapsed_ms"] if a["attempted"] else 0)


def ratio(s):
    return min(r["speedup"] for r in s["measurements"].values()) if s["recommended"] else 1.0


def contrast(s, control, actions):
    if not control or space(s) != space(control):
        return None
    path = [t["candidate_id"] for t in s["attempts"]]
    local = [t["candidate_id"] for t in control["attempts"]]
    change = next((a for a in actions if a["changed"]), None)
    index = change["turn"] - 1 if change else None
    # Only compare a change when Local actually reached the same choice and tried that default.
    aligned = bool(change and index < len(local) and local[:index] == path[:index]
                   and local[index] == change["default"]
                   and (change["selected"] == "stop" or change["selected"] in control["choices"][index]["legal"]))
    a, b = control["costs"], s["costs"]
    return dict(local_path=local, path_changed=path != local, aligned_change=aligned,
                new_measured=[r["candidate_id"] for r in s["attempts"]
                              if r["candidate_id"] not in local and "visible" in r["measurements"]],
                default_measured=aligned and "visible" in control["attempts"][index]["measurements"],
                local_ms=control["search_wall_ms"],
                fewer_trials=len(local) - len(path), fewer_pairs=a["gpu_pairs"] - b["gpu_pairs"],
                pair_wall_saved_ms=a["gpu_wall_ms"] - b["gpu_wall_ms"],
                local_ratio=ratio(control), local_selected=control["selected"],
                missed_local_winner=bool(control["selected"] and control["selected"] not in path))


def results(rows):
    arms = defaultdict(dict)
    for label, i, mode, s in rows:
        arms[mode][label, i] = s
    controls = arms.get("local", {})
    report = {}
    for mode, tasks in arms.items():
        count, failures, skips, issues, outcomes = (Counter() for _ in range(5))
        cases = {}
        models = set()
        for (label, i), s in tasks.items():
            c, compiler = s["costs"], s["compiler"]
            calls = c["models"]
            count.update(calls["tokens"])
            probe = compiler["probe"]
            count["probe_ms"] += probe.get("inductor", probe).get("execution", {}).get("elapsed_ms", 0)
            count.update(tasks=1, recommended=int(s["recommended"]), pairs=c["gpu_pairs"],
                         final_passed=int(s["final_validation"]["status"] == "passed"),
                         final_checked=int("check" in s["final_validation"]),
                         worker_ms=s["elapsed_current_process_ms"], prepares=compiler["prepares"],
                         confirmed=compiler["confirmed"], pair_wall_ms=c["gpu_wall_ms"],
                         prepare_ms=compiler["prepare_ms"], attempted=calls["model_calls"], model_ms=calls["model_ms"],
                         unknown_duration=calls["model_durations_unknown"], pilot_ms=s.get("pilot", {}).get("wall_ms", 0))
            decisions = s.get("agent_decisions", [])
            models.update(d["audit"]["model"] for d in decisions)
            skips.update(d["reason"] for d in s.get("agent_skips", []))
            actions = [action_record(s, d, count, failures) for d in decisions]
            trials = [trial_record(t, count, issues) for t in s["attempts"]]
            outcomes.update(t["outcome"] for t in trials)
            control = contrast(s, controls.get((label, i)), actions)
            if control:
                count["changed_paths"] += control["aligned_change"] and control["path_changed"]
                count["additional_measured"] += len(control["new_measured"])
            fresh = s.get("deployment", {}).get("fresh_process", {})
            cases[f"{label}-{i}"] = dict(actions=actions, deployed_ratio=ratio(s), pairs=c["gpu_pairs"],
                search_ms=s["search_wall_ms"], model_ms=calls["model_ms"], pair_wall_ms=c["gpu_wall_ms"],
                same_space=control is not None, comparison=control, trials=trials, selected=s["selected"],
                stop=s["stop"], expected_calls=compiler["policy"]["expected_calls"],
                run_id=s["run_id"], reused_pairs=s["reused_pairs"], skips=s.get("agent_skips", []),
                research_break_even=compiler["research_break_even"], deployment_scope=fresh.get("scope"),
                deployment=fresh.get("estimate"), deployment_failure=s.get("deployment_failure"))
        cohorts = defaultdict(list)
        for case in cases.values():
            cohorts["all"].append(case)
            if case["same_space"]:
                cohorts["matched"].append(case)
            # Cohorts can overlap across turns. Each task contributes once per cohort.
            for key in {"fallback" if a["status"] == "fallback" else "changed" if a["changed"] else "default"
                        for a in case["actions"]}:
                cohorts[key].append(case)
        groups = {}
        for key, subset in cohorts.items():
            times = [c["search_ms"] for c in subset if c["search_ms"] is not None]
            groups[key] = dict(n=len(subset), timed=len(times), mean_search_ms=mean(times) if times else None,
                               geometric_speedup=geometric_mean(c["deployed_ratio"] for c in subset))
            if key == "matched":
                groups[key]["local_geometric_speedup"] = geometric_mean(c["comparison"]["local_ratio"] for c in subset)
                both = [c for c in subset if c["search_ms"] is not None and c["comparison"]["local_ms"] is not None]
                groups[key].update(paired_times=len(both),
                    search_delta_ms=sum(c["search_ms"] - c["comparison"]["local_ms"] for c in both),
                    pair_wall_saved_ms=sum(c["comparison"]["pair_wall_saved_ms"] for c in subset),
                    fewer_pairs=sum(c["comparison"]["fewer_pairs"] for c in subset))
        count["skipped"] = sum(skips.values())
        report[mode] = dict(counts=count, planner_models=sorted(models), skips=skips, fallbacks=failures,
                            outcomes=outcomes, issues=issues, cohorts=groups, cases=cases)
    return report
