"""Empirical checks on comparable, ordered samples. No samples are discarded."""
from collections import defaultdict
from statistics import median

from kernelagent.agent.facts import INCONCLUSIVE

SHIFT = 1.5


def measurement_quality(pairs):
    issues, batches = [], defaultdict(list)
    insufficient = False

    def compare(left, right, kind, source):
        centers = median(left), median(right)
        low, high = sorted(centers)
        spread = max(median(abs(x - center) for x in side) for side, center in zip((left, right), centers))
        if high > low * SHIFT and high - low > 3 * spread:
            issues.append({"kind": kind, "source": source, "ratio": high / low,
                           "low_ms": low, "high_ms": high, "mad_ms": spread})

    for pair in pairs:
        name = pair["id"]
        sides = pair["samples_ms"]
        for index, (role, samples) in enumerate(zip(pair["order"], sides, strict=True)):
            tag = f"{name}/{index}"
            batches[role].append((tag, median(samples)))
            if len(samples) < 5:
                insufficient = True
                continue
            width = max(3, len(samples) // 3)
            compare(samples[:width], samples[-width:], "early_late", [tag, width, len(samples)])
            center = median(samples)
            if max(samples) > 3 * center and sum(x > 3 * center for x in samples) == 1:
                issues.append({"kind": "spike", "source": [tag, samples.index(max(samples))],
                               "ratio": max(samples) / center})
        if pair["phase"] == "aa":
            compare(*sides, "aa", [name])
    for role, rows in batches.items():
        if len(rows) >= 4:
            width = max(2, len(rows) // 3)
            values = [value for _, value in rows]
            compare(values[:width], values[-width:], "batch", [role, rows[0][0], rows[-1][0], width])
    drift = any(issue["kind"] != "spike" for issue in issues)
    state = "insufficient_data" if insufficient or not pairs else "unstable" if drift else "stable"
    return {"status": state, "shift_ratio": SHIFT, "issues": issues}


def qualify(stats, pairs):
    quality = measurement_quality(pairs)
    return {**stats, "quality": quality, "raw_verdict": stats["verdict"],
            "verdict": stats["verdict"] if quality["status"] == "stable" else INCONCLUSIVE}


def resolution(quality, noise_ms, *, stage_ms=None, local_ms=None, speedup=None, isolated=False, retry=False):
    """Only an isolated, non-overlapping substitution supports a hard upper bound."""
    status = quality["status"]
    result = {"baseline_latency_ms": stage_ms, "empirical_noise_ms": noise_ms,
              "estimated_saving_ms": None, "optimistic_saving_ms": None, "signal_to_noise_ratio": None}
    action, reason = "continue", "unknown_benefit"
    if isolated and stage_ms and local_ms and local_ms < stage_ms:
        result["optimistic_saving_ms"] = local_ms
        if speedup:
            saving = local_ms * (1 - 1 / speedup)
            result.update(estimated_saving_ms=saving, signal_to_noise_ratio=saving / noise_ms if noise_ms else None,
                          estimated_total_speedup=stage_ms / (stage_ms - saving))
            reason = "limited_exploration" if saving <= noise_ms else "measurable"
        if noise_ms > 4 * local_ms:
            status, action, reason = "resolution_limited", "stop", "upper_bound_below_noise"
    if quality["status"] != "stable":
        status = quality["status"]
        action, reason = ("recalibrate" if retry else "stop"), "measurement_" + status
    return {**result, "status": status, "action": action, "reason": reason}
