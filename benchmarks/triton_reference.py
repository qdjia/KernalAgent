"""Handwritten feasibility study. This kernel is not an Agent proposal."""

import argparse
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from kernalagent.benchmarking.costs import cache_state
from kernalagent.benchmarking.experiment import save_result
from kernalagent.benchmarking.pair import execution_lock, fingerprint
from kernalagent.runtime.inductor import environment, prepare
from kernalagent.runtime.inputs import inputs_for
from kernalagent.runtime.trials import check_candidate, measure_pairs, sysinfo

BLOCK = 256
SETTINGS = dict(warmup=12, samples=21, block_size=8, rounds=3, rtol=.001, atol=.0001)


def eager(x, residual):
    return (x.float().sigmoid() * x.float() + residual.float()).to(x.dtype)


def run_case(size, dtype):
    import torch
    import triton
    from benchmarks.triton_kernel import fused

    arg = dict(shape=[size], dtype=dtype, device="cuda")
    case = dict(args=[arg, arg], name=f"{dtype}-{size}", seed=71)
    inputs, digest = inputs_for(case)
    grid = (triton.cdiv(size, BLOCK),)
    row = dict(case=case, inputs=digest, cache=cache_state(), comparisons={})
    x, residual = inputs
    out = torch.empty_like(x)
    torch.cuda.synchronize()
    start = perf_counter()
    fused.warmup(x, residual, out, size, BLOCK, grid=grid)
    row["jit_or_cache_ms"] = (perf_counter() - start) * 1000

    def manual(x, residual):
        output = torch.empty_like(x)
        fused[grid](x, residual, output, size, BLOCK)
        return output

    def first(*args):
        torch.cuda.synchronize()
        start = perf_counter()
        result = manual(*args)
        torch.cuda.synchronize()
        row["first_launch_ms"] = (perf_counter()-start)*1000
        return result

    settings = dict(SETTINGS, case=case)
    row["triton"] = check_candidate(eager, manual, inputs, settings, first=first)
    row["inductor"], compiled = prepare(eager, eager, inputs, settings, fingerprint(case))
    functions = {"eager": eager}
    if row["inductor"]["passed"]:
        functions["inductor"] = compiled.fn
    if row["triton"]["passed"]:
        functions["triton"] = manual
    with TemporaryDirectory(prefix="ka-ref-") as temp:
        for left, right in combinations(functions, 2):
            name = f"{left}-{right}"
            pair = dict(baseline=functions[left], candidate=functions[right])
            row["comparisons"][name] = measure_pairs(
                Path(temp)/name, case["name"], pair, inputs, settings, fingerprint([case, digest, name]),
                lambda *_: None, quality=True)
            for record in row["comparisons"][name]["pairs"]:
                del record["evidence"]  # samples inline, no external files
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    import torch

    with execution_lock(Path.home()/".kernalagent/gpu-benchmark.lock"), torch.no_grad():
        env = environment()
        report = dict(environment=env, settings=SETTINGS, block=BLOCK, cases=[], origin="handwritten")
        if not env["cuda"] or not env["triton"]:
            report["failure"] = "no_cuda" if not env["cuda"] else "triton_missing"
            save_result(args.output, report)
            return 1
        report["runtime"] = sysinfo()
        for dtype in ("float32", "float16"):
            for size in (1009, 262144, 4194307):
                row = run_case(size, dtype)
                report["cases"].append(row)
                print(dtype, size, row["triton"]["passed"], row["inductor"]["passed"], flush=True)
        save_result(args.output, report)
        return int(any(len(row["comparisons"]) != 3 for row in report["cases"]))


if __name__ == "__main__":
    raise SystemExit(main())
