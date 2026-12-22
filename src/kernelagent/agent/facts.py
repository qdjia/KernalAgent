"""Program-derived facts and the conditions under which a model may cite them."""

from math import isfinite

INCONCLUSIVE = "当前数据不足以确认收益"
VERDICTS = {INCONCLUSIVE: "inconclusive", "候选更快": "candidate_faster", "候选更慢": "candidate_slower"}
UNITS = {"speedup": "ratio", "delta": "ms", "noise": "ms", "rounds": "pairs",
         "correctness": "bool", "verdict": "category", "quality": "category", "remaining_budget": "pairs"}


def fact_table(assessments, evidence, remaining):
    def row(scene, comparison, metric, value, artifacts):
        return {"scenario": scene, "comparison": comparison, "metric": metric, "value": value,
                "unit": UNITS[metric], "artifacts": artifacts}

    facts = {f"task/remaining_budget/{remaining}": row(None, None, "remaining_budget", remaining, ["plan.json"])}
    for scene, group in assessments.items():
        for baseline, result in group.items():
            aa = sorted(ref for ref, pair in evidence.items() if pair["scenario"] == scene and pair["phase"] == "aa"
                        and pair["comparison"] in {baseline, result.get("candidate")})
            ab = sorted(ref for ref, pair in evidence.items() if pair["scenario"] == scene and pair["phase"] == "ab"
                        and pair["comparison"] == baseline)
            if len(ab) != result["rounds"] or not aa or not ab:
                raise ValueError(f"{scene}/{baseline}: missing verified A/A or A/B evidence")
            values = {
                "speedup": (result["median_speedup"], ab), "delta": (result["median_delta_ms"], ab),
                "noise": (result["threshold_ms"], aa), "rounds": (len(ab), ab),
                "correctness": (all(evidence[ref]["correctness_passed"] for ref in aa + ab), aa + ab),
                "verdict": (VERDICTS[result["verdict"]], aa + ab),
            }
            if "quality" in result:
                values["quality"] = (result["quality"]["status"], aa + ab)
            for metric, (value, artifacts) in values.items():
                identity = f"{scene}/{baseline}/{metric}/{len(ab)}"
                facts[identity] = row(scene, baseline, metric, value, artifacts)
    return facts


def reason_options(action, facts):
    """Enumerate only claims supported by a complete, correctly scoped fact set."""
    parameters = action["parameters"]
    budget_key = next(key for key, item in facts.items() if item["metric"] == "remaining_budget")
    budget = facts[budget_key]
    if budget["unit"] != UNITS["remaining_budget"] or type(budget["value"]) is not int:
        return []
    if action["kind"] == "finish" and parameters["stop_reason"] == "budget_exhausted" and budget["value"] == 0:
        return [{"reason_code": "budget_exhausted", "fact_ids": [budget_key]}]

    groups = {}
    for key, item in facts.items():
        scene, baseline, metric = item["scenario"], item["comparison"], item["metric"]
        if scene is not None and (action["kind"] == "finish" or (scene, baseline) == (
            parameters["scenario"], parameters["comparison"],
        )):
            groups.setdefault((scene, baseline), {})[metric] = (key, item)

    options = []
    for group in groups.values():
        required = ("speedup", "delta", "noise", "rounds", "correctness", "verdict")
        if not all(name in group and group[name][1]["unit"] == UNITS[name] and group[name][1]["artifacts"]
                   for name in required):
            continue
        speedup, delta, noise, rounds, correct, verdict = (group[name][1]["value"] for name in required)
        if (not all(type(value) in (int, float) and isfinite(value) for value in (speedup, delta, noise))
            or speedup <= 0 or noise < 0 or type(rounds) is not int or rounds < 2):
            continue
        if "quality" in group and group["quality"][1]["value"] != "stable":
            if action["kind"] != "finish":
                continue
            selected = "uncertain_evidence", ("verdict", "rounds", "quality")
        elif verdict == "inconclusive" and (action["kind"] == "finish" or budget["value"] > 0):
            selected = ("below_noise", ("delta", "noise")) if abs(delta) <= noise else (
                "uncertain_evidence", ("verdict", "rounds"),
            )
        elif action["kind"] == "finish" and correct is True and verdict in ("candidate_faster", "candidate_slower"):
            if verdict == "candidate_faster" and delta > noise and speedup > 1:
                selected = "replacement_supported", ("correctness", "delta", "noise", "speedup", "verdict")
            elif verdict == "candidate_slower" and delta < -noise and speedup < 1:
                selected = "evidence_sufficient", ("correctness", "delta", "noise", "verdict")
            else:
                continue
        else:
            continue
        reason, metrics = selected
        keys = [group[name][0] for name in metrics]
        options.append({"reason_code": reason, "fact_ids": keys})
    return options


def explain(reason, fact_ids, facts):
    values = {facts[key]["metric"]: facts[key] for key in fact_ids}
    scene = next((facts[key]["scenario"] for key in fact_ids if facts[key]["scenario"] is not None), None)
    if reason == "budget_exhausted":
        return f"剩余配对预算为 {values['remaining_budget']['value']}。"
    if reason == "uncertain_evidence" and "quality" in values:
        return f"{scene} 的测量质量为 {values['quality']['value']}，保留原实现。"
    if reason == "uncertain_evidence":
        return f"{scene} 的 {values['rounds']['value']} 轮 A/B 证据仍不足。"
    delta = values["delta"]["value"] * 1000
    limit = values["noise"]["value"] * 1000
    text = f"{scene} 的配对差中位数为 {delta:+.3f} µs，A/A 阈值为 {limit:.3f} µs"
    if reason == "replacement_supported":
        return f"{text}，加速比中位数为 {values['speedup']['value']:.4f}×，正确性校验通过。"
    return text + "。"
