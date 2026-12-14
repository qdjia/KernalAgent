"""Visible-only traces of sealed eager source programs."""

from pathlib import Path
from time import perf_counter

from .experiment import load_object
from .pair import execution_lock
from .portfolio import sha256
from .source_runtime import load_entry, materialize_cases, profile_entry
from .source_task import open_source_evidence, sysinfo

COPY_OPS = {"aten._to_copy", "aten.copy_", "aten.clone", "aten.contiguous"}
SCOPE = ("Profiler observation over three calls. Kernel count and summed kernel activity are separate. "
         "Distinct output storage is observed against that dispatch's inputs; it does not measure allocation or memory traffic. "
         "Use the untraced A/A and A/B evidence for timing conclusions.")


def revision_seed(path, plan, conditions):
    seed = plan["revision_seed"]
    if sha256(path) != seed["sha256"]:
        raise ValueError("revision seed archive fingerprint differs")
    with open_source_evidence(path) as (bundle, _):
        summary = load_object(bundle / "summary.json")
        trial = next(row for row in summary["attempts"] if row["candidate_id"] == seed["candidate_id"])
        choice = next(row for row in summary["choices"] if row["candidate_id"] == seed["candidate_id"])
        if (trial["outcome"] != "within_noise" or not choice["proposal"] or summary["run_id"] != seed["run_id"] or
                summary["proposal"]["holdouts"] != plan["holdouts"] or any(
                    summary[key] != conditions[key] for key in ("source_sha256", "inputs_sha256", "entry", "runtime"))):
            raise ValueError("revision requires a comparable, verified seed candidate with unconfirmed benefit")
        code = (bundle / trial["folder"] / "candidate.py").read_bytes().decode("utf-8")
        return trial, choice, load_object(bundle / "profile.json")["result"], code


def execution_comparison(paths, entry, settings, raw, holdouts):
    started = perf_counter()
    visible = {case["name"] for case in settings["scenarios"]} - set(holdouts)
    selected = {**settings, "scenarios": [case for case in settings["scenarios"] if case["name"] in visible]}
    raw = {**raw, "scenarios": [case for case in raw["scenarios"] if case["name"] in visible]}
    cases, _ = materialize_cases(selected, raw, include_references=False)
    programs = {role: path.read_bytes().decode("utf-8") for role, path in paths.items()}
    functions = {role: load_entry(code, paths[role], entry) for role, code in programs.items()}
    scenes = {}
    for case, inputs, digests in cases:
        roles = {}
        for role, fn in functions.items():
            path = paths[role]
            lines = programs[role].splitlines()
            trace = profile_entry(fn, path, inputs, execution=True)
            dispatches = trace["execution"]["dispatches"]
            repeats = trace["repeats"]
            sequence = dispatches[:len(dispatches) // repeats]
            roles[role] = {"sha256": sha256(path), "repeats": repeats, "limitation": trace["limitation"],
                           "activities": trace["activities"], "rows": trace["rows"],
                           "sequence": [{**row, "expression": lines[row["line"] - 1].strip() if row["line"] else None}
                                        for row in sequence],
                           "dispatch_count": len(dispatches), **{key: value for key, value in trace["execution"].items()
                                                                if key != "dispatches"}}
        scenes[case["name"]] = {"input_sha256": digests, **roles}
    return {"scope": SCOPE, "scenarios": scenes, "trace_wall_ms": (perf_counter() - started) * 1000}


def execution_facts(comparison):
    facts = {}
    for name, scene in comparison["scenarios"].items():
        for role in ("baseline", "candidate"):
            trace = scene[role]
            prefix = f"execution/{name}/{role}"
            facts[f"{prefix}/totals"] = {key: trace[key] for key in (
                "repeats", "dispatch_count", "kernel_count", "kernel_cuda_us", "device_copy_or_set_events")}
            facts[f"{prefix}/aten"] = [{"line": row["line"], "operator": row["operator"],
                                        "copy_op": row["operator"].rsplit(".", 1)[0] in COPY_OPS,
                                        "distinct_outputs": len(row["distinct_outputs"])}
                                       for row in trace["sequence"]]
    return facts


def execution_signature(trace):
    return ([(row["operator"].rsplit(".", 1)[0], row["distinct_outputs"]) for row in trace["sequence"]],
            trace["dispatch_count"], trace["kernel_count"], trace.get("kernel_names"), trace["device_copy_or_set_events"])


def private_scenarios(plan):
    if "input_digests" in plan:
        return ["selection"]
    return (plan.get("proposal") or plan).get("holdouts", [])


def trace_bundle(bundle, candidate):
    import torch

    from .source_timing_study import frozen_sources

    origin, paths, specification = frozen_sources(bundle, candidate)
    summary = load_object(bundle / "summary.json")
    holdouts = private_scenarios(load_object(bundle / "plan.json")["result"])
    with execution_lock(Path.home() / ".kernalagent/gpu-benchmark.lock"), torch.no_grad():
        result = execution_comparison(paths, origin["entry"], summary["inputs"], load_object(specification), holdouts)
        result.update(origin=origin, runtime=sysinfo())
    return result
