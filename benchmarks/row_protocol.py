"""Bounded pre-study on archived, verified Visible implementations. No model requests."""
import argparse
from multiprocessing import get_context
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from benchmarks.evaluate_triton import ROW_TIMING, TIMING
from kernelagent.benchmarking.experiment import load_object, save_result
from kernelagent.benchmarking.pair import execution_lock, fingerprint
from kernelagent.evidence.verify import open_source_evidence
from kernelagent.runtime import inductor as engine
from kernelagent.runtime.inputs import inputs_for, load_entry
from kernelagent.runtime.trials import measure_pairs, pair_schedule, paired_statistics, verify_pair_samples

OPTIONS = (TIMING, dict(TIMING, warmup=128), ROW_TIMING)
LOADS = ("llama", "square", "chain", "small")


def sequence(index):
    order = [(index+j) % len(OPTIONS) for j in range(len(OPTIONS))]
    return order + order[::-1]


def crossover(root, i, label):
    import torch

    records = []
    with execution_lock(Path.home()/".kernelagent/gpu-benchmark.lock"), torch.no_grad():
        name = "square" if label == "small" else label
        archive = root / ("kaf" if name == "chain" else "kb1") / f"{name}-0-local.zip"
        with open_source_evidence(archive) as (folder, _):
            summary = load_object(folder/"summary.json")
            trial = summary["attempts"][0]
            case = summary["inputs"]["scenarios"][0]
            if label == "small":
                case["args"][0]["shape"] = [32, 257]
            args, digests = inputs_for(case)
            src = folder/"original.py"
            file = folder/trial["folder"]/"candidate.py"
            kernel = engine.symbol(trial["candidate_id"])
            base = load_entry(src.read_text("utf8"), src, summary["entry"])
            fn = load_entry(file.read_text("utf8"), file, summary["entry"], kernel=kernel)
            context = fingerprint([summary["source_sha256"], trial["candidate_sha256"], digests])
            check, compiled = engine.prepare(base, fn, args, dict(TIMING, kernel=kernel, case=case), context)
            if not check["passed"]:
                raise ValueError(check)
            for choice in sequence(i):
                with TemporaryDirectory() as tmp:
                    result = measure_pairs(Path(tmp), label, dict(baseline=base, candidate=fn), args,
                                           OPTIONS[choice], context, lambda *_: None, quality=True,
                                           compiled=compiled, binding=dict(candidate_id=trial["candidate_id"]))
                records.append(dict(label=label, choice=choice, context=context, pairs=result["pairs"]))
    return records


def select(records):
    expected = [(label, choice) for i, label in enumerate(LOADS) for choice in sequence(i)]
    if [(r["label"], r["choice"]) for r in records] != expected:
        raise ValueError("incomplete or reordered crossover")
    identities = {}
    for row in records:
        label = row["label"]
        timing = OPTIONS[row["choice"]]
        for pair, (key, phase, order) in zip(row["pairs"], pair_schedule(label, timing["rounds"]), strict=True):
            verify_pair_samples(pair, timing["samples"], key)
            candidate = pair["binding"]["candidate_id"]
            binary = pair.get("execution", {}).get("binaries")
            if ((pair["id"], pair["phase"], pair["order"]) != (f"{candidate}/{key}", phase, order)
                    or "candidate" in order and (len(binary) != 1 or pair["execution"]["graphs"] != 1
                        or pair["execution"]["dispatches"] != order.count("candidate") * engine.calls_per_arm(timing))):
                raise ValueError("crossover dispatch or pair differs")
            if binary:
                identity = row["context"], candidate, binary
                if identities.setdefault(label, identity) != identity:
                    raise ValueError("crossover implementation or inputs changed")
    # Maximize stable contrasts, then resolved noise floors, then favor low relative noise and cost.
    scores = []
    for i, option in enumerate(OPTIONS):
        rows = [r for r in records if r["choice"] == i]
        stats = [paired_statistics(r["pairs"], quality=True) for r in rows]
        stable = [s for s in stats if s["quality"]["status"] == "stable"]
        resolved = sum(s["threshold_ms"] < min(s["baseline_ms"], s["candidate_ms"]) for s in stable)
        noise = median(s["threshold_ms"]/s["baseline_ms"] for s in stats)
        cost = sum(p["gpu_wall_ms"] for r in rows for p in r["pairs"])
        scores.append((-len(stable), -resolved, noise, cost))
        print(option, len(stable), resolved, noise, cost)
    return OPTIONS[scores.index(min(scores))]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--collect", type=Path, help="results root containing kb1 and kaf")
    args = parser.parse_args()
    if args.collect:
        # Kineto needs a fresh Windows process. Run only one GPU workload at a time.
        with get_context("spawn").Pool(1, maxtasksperchild=1) as pool:
            batches = pool.starmap(crossover, [(args.collect, i, name) for i, name in enumerate(LOADS)], chunksize=1)
        save_result(args.file, dict(options=list(OPTIONS), records=sum(batches, [])))
    study = load_object(args.file)
    if study["options"] != list(OPTIONS):
        raise ValueError("timing options changed")
    print("selected", select(study["records"]))
