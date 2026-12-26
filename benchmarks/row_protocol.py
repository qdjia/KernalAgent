"""Cost-bounded crossover on verified Visible implementations. No model requests."""
import argparse
from multiprocessing import get_context
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from benchmarks.evaluate_triton import ROW_TIMING, TIMING, WARM_TIMING
from kernelagent.benchmarking.experiment import load_object, save_result
from kernelagent.benchmarking.pair import execution_lock, fingerprint
from kernelagent.benchmarking.quality import verify_intervals
from kernelagent.evidence.verify import open_source_evidence
from kernelagent.runtime import inductor as engine
from kernelagent.runtime.inputs import inputs_for, load_entry
from kernelagent.runtime.trials import measure_pairs, pair_schedule, paired_statistics, verify_check, verify_pair_samples

OPTIONS = (TIMING, WARM_TIMING, ROW_TIMING)
LOADS = ("llama", "square", "chain", "small")
# v1 had no repetition IDs. Pin the published sequence, including the small
# specialization, rather than accepting self-consistent replacements.
LEGACY = "04e1d7a50a563d8414d0439860597c77b959682e30c70e739715536d496f47d8"


def sequence(index):
    order = [(index+j) % len(OPTIONS) for j in range(len(OPTIONS))]
    return order + order[::-1]


def source(root, label):
    name = "square" if label == "small" else label
    return open_source_evidence(root / ("kaf" if name == "chain" else "kb1") / f"{name}-0-local.zip")


def workload(folder, label):
    summary = load_object(folder/"summary.json")
    trial = summary["attempts"][0]
    case = summary["inputs"]["scenarios"][0]
    if label == "small":
        case["args"][0]["shape"] = [32, 257]
        # SHA256 of the frozen CPU generator's logical fp32 bytes, seed 7.
        digests = ["c58dd3d5f6e47dc6ac8115217ea5e0c15499742c7fa4715f341c279099faa0f1"]
    else:
        digests = load_object(folder/"plan.json")["result"]["input_digests"]["visible"]
    context = fingerprint([summary["source_sha256"], trial["candidate_sha256"], digests])
    return summary["entry"], trial, case, digests, context


def crossover(root, i, label):
    import torch

    records = []
    with execution_lock(Path.home()/".kernelagent/gpu-benchmark.lock"), torch.no_grad(), source(root, label) as (folder, _):
        entry, trial, case, digests, context = workload(folder, label)
        args, actual = inputs_for(case)
        if actual != digests:
            raise ValueError("Visible generator changed")
        src = folder/"original.py"
        file = folder/trial["folder"]/"candidate.py"
        kernel = engine.symbol(trial["candidate_id"])
        base = load_entry(src.read_text("utf8"), src, entry)
        fn = load_entry(file.read_text("utf8"), file, entry, kernel=kernel)
        check, compiled = engine.prepare(base, fn, args, dict(TIMING, kernel=kernel, case=case), context)
        if not check["passed"]:
            raise ValueError(check)
        for j, choice in enumerate(sequence(i)):
            with TemporaryDirectory() as tmp:
                result = measure_pairs(Path(tmp), label, dict(baseline=base, candidate=fn), args,
                                       OPTIONS[choice], context, lambda *_: None, quality=True,
                                       compiled=compiled, binding=dict(candidate_id=trial["candidate_id"]))
            pairs = result["pairs"]
            records.append(dict(label=label, choice=choice, context=context, pairs=pairs,
                                receipt=fingerprint([label, j, context, OPTIONS[choice], pairs])))
    return dict(check=check, records=records)


def select(records, root=Path("results"), checks=None):
    if checks is None and fingerprint(records) != LEGACY:
        raise ValueError("unbound or changed legacy crossover")
    expected = [(label, choice) for i, label in enumerate(LOADS) for choice in sequence(i)]
    if fingerprint([[r["label"], r["choice"]] for r in records]) != fingerprint(expected):
        raise ValueError("incomplete or reordered crossover")
    if checks is not None and set(checks) != set(LOADS):
        raise ValueError("missing preparation checks")
    seen = set()
    for label in LOADS:
        with source(root, label) as (folder, _):
            _, trial, case, _, context = workload(folder, label)
        candidate = trial["candidate_id"]
        binary = trial["correctness"]["visible"]["execution"]["binary"] if label != "small" else None
        if checks is not None:
            check = checks[label]
            engine.validate_preparation(check, context, case=case, kernel=engine.symbol(candidate))
            verify_check(case, check, TIMING)
            if not check["passed"] or binary and check["execution"]["binary"] != binary:
                raise ValueError("different binary or failed preparation")
            binary = check["execution"]["binary"]
        for j, row in enumerate(r for r in records if r["label"] == label):
            timing = OPTIONS[row["choice"]]
            pairs = row["pairs"]
            if row["context"] != context or checks is not None and row["receipt"] != fingerprint(
                    [label, j, context, timing, pairs]):
                raise ValueError("crossover source, input or repetition differs")
            for pair, (key, phase, order) in zip(pairs, pair_schedule(label, timing["rounds"]), strict=True):
                verify_pair_samples(pair, timing["samples"], key)
                verify_intervals(pair, timing["block_size"])
                digest = fingerprint(pair["samples_ms"])
                if digest in seen or (pair["id"], pair["phase"], pair["order"], pair["binding"]) != (
                        f"{candidate}/{key}", phase, order, dict(candidate_id=candidate)):
                    raise ValueError("duplicated or mismatched measurement")
                seen.add(digest)
                if "candidate" in order:
                    info = pair["execution"]
                    if (binary and info["binaries"] != [binary] or info["graphs"] != 1
                            or info["dispatches"] != order.count("candidate") * engine.calls_per_arm(timing)
                            or not 0 < info["warmup_ms"] <= pair["gpu_wall_ms"]):
                        raise ValueError("crossover dispatch differs")

    # Train on the forward pass only. Report reverse-order observations without reselection.
    for repeat in (0, 1):
        scores = []
        for i, option in enumerate(OPTIONS):
            rows = [r for r in records if r["choice"] == i][repeat::2]
            stats = [paired_statistics(r["pairs"], quality=True) for r in rows]
            stable = [s for s in stats if s["quality"]["status"] == "stable"]
            resolved = sum(s["threshold_ms"] < min(s["baseline_ms"], s["candidate_ms"]) for s in stable)
            noise = median(s["threshold_ms"]/s["baseline_ms"] for s in stats)
            cost = sum(p["gpu_wall_ms"] for r in rows for p in r["pairs"])
            scores.append((-resolved, -len(stable), noise, cost, i))
            print(("forward", "reverse")[repeat], option["warmup"], option["block_size"], len(stable), resolved, noise, cost)
        if not repeat:
            cap = 1.5 * min(s[3] for s in scores)
            choice = min(s for s in scores if s[3] <= cap)[-1]
    return OPTIONS[choice]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--collect", type=Path, help="results root containing kb1 and kaf")
    args = parser.parse_args()
    if args.collect:
        if args.file.exists():
            parser.error("use a new crossover file")
        with get_context("spawn").Pool(1, maxtasksperchild=1) as pool:
            batches = pool.starmap(crossover, [(args.collect, i, name) for i, name in enumerate(LOADS)], chunksize=1)
        save_result(args.file, dict(options=list(OPTIONS), checks={k:b["check"] for k,b in zip(LOADS,batches)},
                                    records=[r for b in batches for r in b["records"]]))
    study = load_object(args.file)
    if fingerprint(study["options"]) != fingerprint(OPTIONS):
        raise ValueError("timing options changed")
    print("selected", select(study["records"], args.collect or args.file.parent, study.get("checks")))
