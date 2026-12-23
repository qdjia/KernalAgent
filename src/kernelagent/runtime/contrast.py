"""One budgeted Visible comparison of two already verified Triton plans."""

from kernelagent.benchmarking.pair import fingerprint
from kernelagent.runtime import inductor as engine
from kernelagent.runtime.inputs import load_entry, validation_case
from kernelagent.runtime.trials import (cached, measure_pairs, pair_schedule, read_checkpoint, verify_bound_pair,
                                        verify_check, verify_measurements)


def compare(directory, plan, settings, trials, *, live=None, closed=False, restarts=None):
    case = validation_case(plan, settings["scenarios"][0])
    arms = {}
    for role, trial in zip(("baseline", "candidate"), trials, strict=True):
        check = trial["correctness"]["visible"]
        arms[role] = dict(symbol=engine.symbol(trial["candidate_id"]), binary=check["execution"]["binary"],
                          preparation=fingerprint(check), source=trial["candidate_sha256"])
    binding = dict(candidate_id="direct", scenario="direct", arms=arms, condition_sha256=fingerprint(plan),
                   input_sha256=plan["input_digests"]["visible"], calls_per_arm=engine.calls_per_arm(settings))
    key = fingerprint(binding)
    path = directory / "check-direct.json"
    schedule = list(pair_schedule("direct", settings["rounds"]))
    missing = not path.exists()
    if missing and not closed:
        baseline, objects, inputs, progress, measure = live()
    needs_launch = missing and not closed and any(
        not (directory / "pairs" / (step[0] + ".json")).exists() for step in schedule)
    functions = {}
    failure = None
    for role, trial in zip(arms, trials):
        folder = directory / trial["folder"]
        arm = arms[role]
        kernel = arm["symbol"]
        identity = fingerprint([key, role])
        validation = dict(case, name="direct")
        records = list(engine.restart_records(folder, validation, identity, kernel=kernel))
        for _, check in records:
            verify_check(case, check, settings)
        if restarts is not None:
            restarts.update(records)
        failure = engine.restart_failure(records, arm["binary"])
        if failure:
            break
        if needs_launch:
            obj = objects.get(trial["candidate_id"])
            if obj is None:
                source = folder / "candidate.py"
                fn = load_entry(source.read_bytes().decode(), source, plan["entry"], kernel=kernel)
                check, obj = engine.prepare(baseline, fn, inputs, dict(settings, case=case, kernel=kernel), identity)
                record = engine.record_restart(folder, validation, check, identity, kernel=kernel)
                failure = engine.restart_failure([record], arm["binary"])
                if failure:
                    break
                if not check["passed"]:
                    raise RuntimeError(check["reason"])
            functions[role] = obj
    if failure:
        prefix = []
        for step in schedule:
            name = f"pairs/{step[0]}.json"
            if not (directory / name).exists():
                break
            pair = dict(read_checkpoint(directory/name, fingerprint([key, "direct/"+step[0], step[2]])), evidence=name)
            verify_bound_pair(directory, name, pair, step, binding, settings["samples"])
            prefix.append(pair)
        return dict(pairs=prefix, failure=failure)
    if missing and closed:
        raise ValueError("missing frozen direct comparison")

    def produce():
        result = measure_pairs(directory, "direct", functions, inputs, settings, key, progress,
                               measure=measure, binding=binding, quality=True)
        result.pop("reused_pairs")
        return result

    result, _ = cached(path, key, produce)
    verify_measurements(directory, result, binding, settings, set(), quality=True)
    return result
