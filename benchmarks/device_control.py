"""Serial, diagnostic-only comparisons of like-for-like CUDA entry and graph modes."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.evaluate_triton import control_spec, prepare_controls, verified_backends
from kernelagent.analysis.graph import valid_time
from kernelagent.benchmarking.experiment import load_object, save_result
from kernelagent.benchmarking.graph_replay import capture
from kernelagent.benchmarking.pair import execution_lock, fingerprint
from kernelagent.benchmarking.quality import intervals
from kernelagent.evidence.verify import open_source_evidence
from kernelagent.runtime.inputs import alternatives, validation_case
from kernelagent.runtime.trials import check_candidate, measure_pairs, pair_schedule, paired_statistics, verify_check, verify_pair_record

MODES = ("entry", "graph", "graph_copy")


def comparisons(names):
    for left, right in (("eager", "triton"), ("eager", "inductor"), ("eager", "native"),
                        ("native", "triton"), ("inductor", "triton")):
        if left in names and right in names:
            yield left, right


def binding(spec, setup, mode, left, right):
    interval = dict(mode=mode, copy_inputs=mode == "graph_copy", calls_per_sample=spec["timing"]["block_size"])
    return dict(candidate_id=f"{mode}-{left}-{right}", interval=interval,
                context=fingerprint([spec, setup, left, right, interval]))


def collect(folder, summary, plan, spec):
    import torch

    timing = spec["timing"]
    with execution_lock(Path.home()/".kernelagent/gpu-benchmark.lock"), torch.no_grad(), TemporaryDirectory() as tmp:
        args, functions, _, checks = prepare_controls(folder, summary, plan, spec)
        base = functions["eager"]
        if spec["native"]:
            def native(x):
                return torch.softmax(x, dim=-1)

            checks["native"] = check_candidate(base, native, args, timing, first=native)
            if checks["native"]["passed"]:
                functions["native"] = native
        _, alternate = next(alternatives(args, validation_case(plan, spec["scenario"])))
        modes = dict(entry=functions, graph={}, graph_copy={})
        graphs = {}
        for name, fn in functions.items():
            try:
                runs, graphs[name] = capture(fn, base, args, alternate, timing)
            except (RuntimeError, ValueError) as error:
                graphs[name] = dict(unavailable=type(error).__name__, reason=str(error).splitlines()[0][:160])
                continue
            for mode, operation in runs.items():
                modes[mode][name] = operation

        setup = dict(checks=checks, graphs=graphs)
        pairs = {}
        for mode, ops in modes.items():
            for left, right in comparisons(ops):
                key = binding(spec, setup, mode, left, right)
                label = key["candidate_id"]
                result = measure_pairs(Path(tmp)/label, "visible", dict(baseline=ops[left], candidate=ops[right]),
                                       args, timing, fingerprint(key), lambda *_: None, binding=key, quality=True)
                pairs[label] = result["pairs"]
                for pair in pairs[label]:
                    del pair["evidence"]  # Samples are inline, no temporary paths survive.
        return dict(spec=spec, setup=setup, pairs=pairs)


def verify(record, spec, plan, summary):
    setup = record["setup"]
    checks = setup["checks"]
    if record["spec"] != spec or set(checks) != ({"inductor", "triton", "native"} if spec["native"] else {"inductor", "triton"}):
        raise ValueError("control source or backends differ")
    names = set(verified_backends(spec, checks, plan, summary))
    if spec["native"]:
        verify_check(spec["scenario"], checks["native"], spec["timing"])
        if checks["native"]["passed"]:
            names.add("native")
    graphs = setup["graphs"]
    if set(graphs) != names:
        raise ValueError("capture checks missing")
    for g in graphs.values():
        if "unavailable" in g:
            if not g["unavailable"] or not g["reason"]:
                raise ValueError("missing capture limitation")
            continue
        if (not valid_time(g["capture_ms"]) or g["capture_ms"] == 0 or type(g["allocated_bytes"]) is not int
                or g["allocated_bytes"] < 0 or len(g["errors"]) != 3 or not all(map(valid_time, g["errors"]))
                or g["errors"][0] != g["errors"][2]):
            raise ValueError("invalid graph validation or cost")
    captured = {n for n in names if "unavailable" not in graphs[n]}
    results = {}
    for mode in MODES:
        for left, right in comparisons(names if mode == "entry" else captured):
            key = binding(spec, setup, mode, left, right)
            label = key["candidate_id"]
            pairs = record["pairs"][label]
            for pair, (idx, phase, order) in zip(pairs, pair_schedule("visible", spec["timing"]["rounds"]), strict=True):
                verify_pair_record(pair, f"{label}/{idx}", phase, order, key, spec["timing"]["samples"])
            results[label] = dict(paired_statistics(pairs, quality=True), left=intervals(pairs, "baseline"),
                                  right=intervals(pairs, "candidate"))
    if results.keys() != record["pairs"].keys():
        raise ValueError("unexpected graph comparison")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("file", type=Path)
    parser.add_argument("--native", action="store_true", help="include torch.softmax on an equivalent single-input entry")
    parser.add_argument("--collect", action="store_true", help="execute trusted pure entries")
    args = parser.parse_args()
    with open_source_evidence(args.archive) as (folder, _):
        plan = load_object(folder/"plan.json")["result"]
        summary = load_object(folder/"summary.json")
        spec = dict(control_spec(plan, summary), native=args.native)
        if not spec["symbol"] or args.native and len(spec["scenario"]["args"]) != 1:
            parser.error("requires a verified fused entry and, for native Softmax, exactly one input")
        if args.collect:
            if args.file.exists():
                parser.error("use a new control file")
            save_result(args.file, collect(folder, summary, plan, spec))
        evidence = load_object(args.file)
        print(evidence["setup"]["graphs"])
        for label, row in verify(evidence, spec, plan, summary).items():
            print(label, row["speedup"], row["quality"]["status"], row["verdict"], row["left"], row["right"])
