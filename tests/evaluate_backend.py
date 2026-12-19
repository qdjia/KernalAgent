"""Fixed, preselected arms from evaluate_generation archives. One fresh process per rotation."""

import argparse
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from kernalagent.experiment import load_object, save_result
from kernalagent.pair import execution_lock, fingerprint
from kernalagent.source_backend import CONFIG, environment, prepare, validate_preparation
from kernalagent.source_runtime import check_reference, checked_call, load_entry, materialize_cases, measure_entry
from kernalagent.source_search import score, verify_check
from kernalagent.source_task import check_candidate, measure_pairs, open_source_evidence, sysinfo, verify_measurements

CASES = "sigmoid two chain post half reduce transformers native small strided consumers bf16".split()
SETTINGS = dict(warmup=12, samples=21, rounds=3, block_size=8)


def rotate(items, index):
    pos = index % len(items)
    return items[pos:] + items[:pos]


def freeze(root):
    tasks = {}
    for name in CASES:
        with open_source_evidence(root / f"graph-{name}.zip") as (folder, _):
            summary = load_object(folder / "summary.json")
            files = {"A": folder / "original.py"}
            if summary["attempts"]:
                files["B"] = folder / summary["attempts"][0]["folder"] / "candidate.py"
            tasks[name] = dict(entry=summary["entry"], sources={k: f.read_bytes().decode() for k, f in files.items()},
                               settings=summary["inputs"] | SETTINGS, inputs_sha256=summary["inputs_sha256"],
                               source_run=summary["run_id"])
    return dict(config=CONFIG, tasks=tasks)


def contrasts(name, checks):
    pairs = ["AB", "AC", "AD", "CD", "BD"] if "B" in checks else ["AC"]
    if name == "native":
        pairs.append("AA")
    return [p for p in pairs if all(checks[arm]["passed"] for arm in p)]


def compare(folder, task, case, args, digest, baseline, functions, rotation):
    settings = task["settings"]
    checks, compiled = {}, {}
    for key in rotate(list(functions), rotation):
        function = functions[key]
        if key in "CD":
            check, obj = prepare(baseline, function, args, settings, fingerprint([task, digest, key]))
            if check["passed"]:
                compiled[obj.fn] = obj
                functions[key] = obj.fn
        else:
            check = check_candidate(baseline, function, args, settings)
        checks[key] = check

    def timed(fn, values, config):
        if fn not in compiled:
            return measure_entry(fn, values, config)
        obj = compiled[fn]
        before = obj.calls
        result = measure_entry(fn, values, config)
        if obj.graphs != 1 or obj.calls - before != config["warmup"] + config["samples"] * config["block_size"]:
            raise RuntimeError("dispatch changed during steady measurement")
        return result

    stats = {}
    for key in rotate(contrasts(case, checks), rotation):
        arms = dict(zip(("baseline", "candidate"), (functions[arm] for arm in key)))
        binding = dict(candidate_id=key, identity=fingerprint([task, digest, checks]))
        stats[key] = measure_pairs(folder, key, arms, args, settings, fingerprint(binding), lambda *_: None,
                                   measure=timed, binding=binding, quality=True)
    return dict(inputs=digest, checks=checks, results=stats)


def run(root, output, rotation, group):
    import torch

    plan = freeze(root)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "fixed.json"
    if path.exists() and fingerprint(load_object(path)) != fingerprint(plan):
        raise ValueError("fixed study changed")
    if not path.exists():
        save_result(path, plan)
    folder = output / str(rotation) / str(group)
    folder.mkdir(parents=True)
    start = perf_counter()
    save_result(folder / "run.json", dict(run_id=uuid4().hex, plan=fingerprint(plan), runtime=sysinfo(), environment=environment()))
    for name in rotate(CASES, rotation)[2*group:2*group+2]:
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
            row = compare(loc, task, name, args, digest, funcs["A"], funcs, rotation)
            row.update(peak_bytes=torch.cuda.max_memory_allocated(), elapsed_ms=(perf_counter()-then)*1000)
            save_result(loc / "result.json", row)
            print(name, label, list(row["results"]), flush=True)
    print("elapsed", perf_counter()-start)


def replay(root, output, rotation):
    plan = freeze(root)
    if fingerprint(load_object(output / "fixed.json")) != fingerprint(plan):
        raise ValueError("source archives differ from frozen study")
    for i, name in enumerate(rotate(CASES, rotation)):
        folder = output / str(rotation) / str(i // 2)
        if load_object(folder / "run.json")["plan"] != fingerprint(plan):
            raise ValueError("run differs from plan")
        task = plan["tasks"][name]
        spec = task["settings"]
        with open_source_evidence(root / f"graph-{name}.zip") as (bundle, _):
            profiles = load_object(bundle / "profile.json")["result"]
        for j, case in enumerate(spec["scenarios"]):
            if j and "capture" not in case:
                continue
            loc = folder / f"{name}-{case['name']}"
            row = load_object(loc / "result.json")
            checks = row["checks"]
            digest = profiles[j]["input_sha256"]
            if row["inputs"] != digest or set(checks) != set("ABCD" if "B" in task["sources"] else "AC"):
                raise ValueError("input or arm coverage differs")
            for key, check in checks.items():
                verify_check(case, check, spec)
                if key in "CD":
                    validate_preparation(check, fingerprint([task, digest, key]))
                if not check["passed"]:
                    print(loc.name, key, check["reason"].splitlines()[0])
            if set(contrasts(name, checks)) != set(row["results"]):
                raise ValueError("missing comparison")
            for key, result in row["results"].items():
                binding = dict(candidate_id=key, identity=fingerprint([task, digest, checks]))
                verify_measurements(loc, result, binding, spec, set(), quality=True, label=key)
                verdict = score({key:checks[key[-1]]}, {key:result})[1]
                print(loc.name, key, verdict, *(round(result[k], 6) for k in
                                               ("baseline_ms", "candidate_ms", "threshold_ms", "speedup")))


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("generation", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("rotation", type=int)
    parser.add_argument("--group", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.replay:
        replay(args.generation, args.output, args.rotation)
        raise SystemExit
    if args.group is None:
        import subprocess
        import sys

        # Keep profiler sessions short. Long Windows processes can stop emitting CUPTI events.
        for group in range(len(CASES) // 2):
            subprocess.run([sys.executable, *sys.argv, "--group", str(group)], check=True)
        sys.exit()
    import torch

    with execution_lock(Path.home() / ".kernalagent/gpu-benchmark.lock"), torch.no_grad():
        run(args.generation, args.output, args.rotation, args.group)
