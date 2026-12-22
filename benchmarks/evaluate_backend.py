"""Fixed, preselected arms from evaluate_generation archives. One fresh process per group."""

import argparse
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from kernelagent.benchmarking.experiment import load_object, save_result
from kernelagent.benchmarking.pair import execution_lock, fingerprint
from kernelagent.runtime.inductor import CONFIG, calls_per_arm, environment, prepare, validate_preparation
from kernelagent.runtime.inputs import check_reference, checked_call, load_entry, materialize_cases, measure_entry
from kernelagent.agent.search import score
from kernelagent.runtime.trials import check_candidate, measure_pairs, sysinfo, verify_check, verify_measurements
from kernelagent.evidence.verify import open_source_evidence

CASES = "sigmoid two chain post half reduce transformers native small strided consumers bf16".split()
SETTINGS = dict(warmup=12, samples=21, rounds=3, block_size=8)
STEADY = SETTINGS | dict(warmup=48, block_size=32)
SLOTS = [(r, g) for r in range(3) for g in range(len(CASES) // 2)]


def rotate(items, index):
    pos = index % len(items) if items else 0
    return items[pos:] + items[:pos]


def freeze(root, settings=SETTINGS):
    tasks = {}
    for name in CASES:
        with open_source_evidence(root / f"graph-{name}.zip") as (folder, _):
            summary = load_object(folder / "summary.json")
            files = {"A": folder / "original.py"}
            if summary["attempts"]:
                files["B"] = folder / summary["attempts"][0]["folder"] / "candidate.py"
            tasks[name] = dict(entry=summary["entry"], sources={k: f.read_bytes().decode() for k, f in files.items()},
                               settings=summary["inputs"] | settings, inputs_sha256=summary["inputs_sha256"],
                               source_run=summary["run_id"])
    return dict(config=CONFIG, tasks=tasks)


def contrasts(name, checks):
    pairs = ["AB", "AC", "AD", "CD", "BD"] if "B" in checks else ["AC"]
    if name == "native":
        pairs.append("AA")
    return [p for p in pairs if all(checks[arm]["passed"] for arm in p)]


def group_cases(rotation, group):
    return rotate(CASES, rotation)[2*group:2*group+2]


def scope(run, name, label):
    return fingerprint([run, name, label])


def compare(folder, task, name, case, args, digest, functions, run):
    rotation = run["rotation"]
    identity = scope(run, name, case["name"])
    baseline = functions["A"]
    settings = task["settings"]
    checks, compiled = {}, {}
    for key in rotate(list(functions), rotation):
        function = functions[key]
        if key in "CD":
            check, obj = prepare(baseline, function, args, dict(settings, case=case), fingerprint([identity, digest, key]))
            if check["passed"]:
                compiled[obj.fn] = (key, obj)
                functions[key] = obj.fn
        else:
            check = check_candidate(baseline, function, args, settings)
        checks[key] = check

    def timed(fn, values, config):
        if fn not in compiled:
            return measure_entry(fn, values, config)
        arm, obj = compiled[fn]
        before = obj.calls
        result = measure_entry(fn, values, config)
        observations.append(dict(arm=arm, backend="inductor", graphs=obj.graphs,
                                 dispatches=obj.calls-before, samples=fingerprint(result)))
        if obj.graphs != 1 or obj.calls - before != calls_per_arm(config):
            raise RuntimeError("dispatch changed during steady measurement")
        return result

    stats, dispatch = {}, {}
    for key in rotate(contrasts(name, checks), rotation):
        observations = dispatch[key] = []
        arms = dict(zip(("baseline", "candidate"), (functions[arm] for arm in key)))
        binding = dict(candidate_id=key, identity=fingerprint([identity, digest, checks]))
        stats[key] = measure_pairs(folder, key, arms, args, settings, fingerprint(binding), lambda *_: None,
                                   measure=timed, binding=binding, quality=True)
    return dict(inputs=digest, checks=checks, results=stats, dispatch=dispatch)


def fixed(root, output, machine=None):
    path = output / "fixed.json"
    if not path.exists() and machine is not None:
        schedule = [dict(rotation=r, group=g, run_id=uuid4().hex, cases=group_cases(r, g)) for r, g in SLOTS]
        plan = dict(version=2, **freeze(root, STEADY), **machine, schedule=schedule)
        save_result(path, plan)
        return plan
    plan = load_object(path)
    if "version" not in plan:
        if machine or fingerprint(plan) != fingerprint(freeze(root)):
            raise ValueError("legacy study requires original archives and read-only replay")
        print("Legacy study: no per-arm dispatch or preassigned run bindings")
        return plan
    slots = plan["schedule"]
    if (plan["version"] != 2 or len({item["run_id"] for item in slots}) != len(SLOTS)
            or not plan["environment"] or not plan["runtime"]["device"]
            or fingerprint(dict(tasks=plan["tasks"], config=plan["config"])) != fingerprint(freeze(root, STEADY))
            or machine and any(plan[k] != v for k, v in machine.items())):
        raise ValueError("study archives, environment or identities differ")
    for item, (r, g) in zip(slots, SLOTS, strict=True):
        if (item["rotation"], item["group"], item["cases"]) != (r, g, group_cases(r, g)):
            raise ValueError("study schedule changed")
    return plan


def assignment(plan, rotation, group):
    return dict(**plan["schedule"][SLOTS.index((rotation, group))], plan=fingerprint(plan),
                runtime=plan["runtime"], environment=plan["environment"])


def run(root, output, rotation, group):
    import torch

    plan = fixed(root, output, dict(runtime=sysinfo(), environment=environment()))
    run_info = assignment(plan, rotation, group)
    folder = output / str(rotation) / str(group)
    folder.mkdir(parents=True)
    start = perf_counter()
    save_result(folder / "run.json", run_info)
    for name in run_info["cases"]:
        task = plan["tasks"][name]
        with open_source_evidence(root / f"graph-{name}.zip") as (bundle, _):
            cases, refs = materialize_cases(task["settings"], load_object(bundle / "input-spec.json"))
        for scene, args, digest in (cases if refs else cases[:1]):
            label = scene["name"]
            loc = folder / f"{name}-{label}"
            torch._dynamo.reset()  # no live plan crosses scenario boundaries
            torch.cuda.reset_peak_memory_stats()
            then = perf_counter()
            funcs = {k: load_entry(task["sources"][s], loc / f"{k}.py", task["entry"])
                     for k, s in zip("ABCD", "ABAB") if s in task["sources"]}
            if refs:
                check_reference(checked_call(funcs["A"], args), refs[label], task["settings"])
            row = compare(loc, task, name, scene, args, digest, funcs, run_info)
            row.update(peak_bytes=torch.cuda.max_memory_allocated(), elapsed_ms=(perf_counter()-then)*1000)
            save_result(loc / "result.json", row)
            print(name, label, list(row["results"]), flush=True)
    save_result(folder / "complete.json", dict(run=fingerprint(run_info), elapsed_ms=(perf_counter()-start)*1000,
                records={p.parent.name:fingerprint(load_object(p)) for p in folder.glob("*/result.json")}))
    print("elapsed", perf_counter()-start)


def runs(output, plan):
    if {p.parent for p in output.glob("*/*/run.json")} != {output/str(r)/str(g) for r, g in SLOTS}:
        raise ValueError("incomplete or unexpected rotation/group")
    seen = set()
    digest = fingerprint(plan)
    first = None if "version" in plan else load_object(output / "0/0/run.json")
    for r, g in SLOTS:
        folder = output / str(r) / str(g)
        record = load_object(folder / "run.json")
        expected = assignment(plan, r, g) if "version" in plan else dict(first, run_id=record["run_id"])
        if (fingerprint(record) != fingerprint(expected) or record["plan"] != digest
                or not record["environment"] or not record["run_id"] or record["run_id"] in seen):
            raise ValueError("duplicate or inconsistent run")
        seen.add(record["run_id"])
        yield r, g, folder, record


def replay(root, output, rotation=None):
    plan = fixed(root, output)
    for r, g, folder, run_info in runs(output, plan):
        if rotation is not None and rotation != r:
            continue
        records = {}
        for name in group_cases(r, g):
            verify_task(root, folder, plan, name, run_info, r, records)
        if set(records) != {p.parent.name for p in folder.glob("*/result.json")}:
            raise ValueError("scenario coverage differs")
        if "version" in plan:
            seal = load_object(folder / "complete.json")
            if seal["run"] != fingerprint(run_info) or seal["records"] != records or not seal["elapsed_ms"] > 0:
                raise ValueError("group seal differs")


def verify_task(root, folder, plan, name, run_info, rotation, records):
    task = plan["tasks"][name]
    spec = task["settings"]
    with open_source_evidence(root / f"graph-{name}.zip") as (bundle, _):
        profiles = load_object(bundle / "profile.json")["result"]
    for j, case in enumerate(spec["scenarios"]):
        if j and "capture" not in case:
            continue
        loc = folder / f"{name}-{case['name']}"
        row = load_object(loc / "result.json")
        records[loc.name] = fingerprint(row)
        modern = "version" in plan
        identity = scope(run_info, name, case["name"]) if modern else task
        checks = row["checks"]
        digest = profiles[j]["input_sha256"]
        arms = "ABCD" if "B" in task["sources"] else "AC"
        if row["inputs"] != digest or set(checks) != set(arms):
            raise ValueError("input or arm coverage differs")
        for key, check in checks.items():
            verify_check(case, check, spec)
            if key in "CD":
                validate_preparation(check, fingerprint([identity, digest, key]), case=case, legacy=not modern)
            if not check["passed"]:
                print(loc.name, key, check["reason"].splitlines()[0])
        keys = rotate(contrasts(name, checks), rotation)
        if modern and (list(row["dispatch"]) != keys or list(row["results"]) != keys
                       or list(checks) != rotate(list(arms), rotation)):
            raise ValueError("comparison order differs")
        if not modern and set(keys) != set(row["results"]):
            raise ValueError("missing comparison")
        files = set()
        for key, result in row["results"].items():
            binding = dict(candidate_id=key, identity=fingerprint([identity, digest, checks]))
            verify_measurements(loc, result, binding, spec, files, quality=True, label=key)
            if modern:
                roles = dict(zip(("baseline", "candidate"), key))
                calls = calls_per_arm(spec)
                observations = [dict(arm=roles[role], backend="inductor", graphs=1, dispatches=calls,
                                     samples=fingerprint(samples))
                                for pair in result["pairs"]
                                for role, samples in zip(pair["order"], pair["samples_ms"], strict=True)
                                if roles[role] in "CD"]
                if fingerprint(observations) != fingerprint(row["dispatch"][key]):
                    raise ValueError("measured dispatch differs")
            verdict = score({key:checks[key[-1]]}, {key:result})[1]
            print(loc.name, key, verdict, *(round(result[k], 6) for k in
                                           ("baseline_ms", "candidate_ms", "threshold_ms", "speedup")))

        if files != {"pairs/" + p.name for p in (loc/"pairs").glob("*.json")}:
            raise ValueError("pair coverage differs")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("generation", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("rotation", nargs="?", choices=range(3), type=int)
    parser.add_argument("--group", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.replay:
        replay(args.generation, args.output, args.rotation)
        raise SystemExit
    if args.rotation is None:
        parser.error("specify rotation 0, 1, 2 or --replay")
    if args.group is None:
        import subprocess
        import sys

        # Keep profiler sessions short. Long Windows processes can stop emitting CUPTI events.
        for group in range(len(CASES) // 2):
            subprocess.run([sys.executable, *sys.argv, "--group", str(group)], check=True)
        sys.exit()
    import torch

    with execution_lock(Path.home() / ".kernelagent/gpu-benchmark.lock"), torch.no_grad():
        run(args.generation, args.output, args.rotation, args.group)
