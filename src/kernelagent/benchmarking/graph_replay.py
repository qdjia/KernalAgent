"""Fixed-address diagnostics for trusted pure single-output tensor entries only."""
from time import perf_counter

from kernelagent.runtime.inputs import OutputMismatch, checked_call, compare_result


def capture(fn, baseline, args, alternate, timing):
    """Return static and copy-inclusive replays. Output is borrowed until the next replay."""
    import torch

    if not all(x.is_cuda and x.is_contiguous() and x.device == args[0].device for x in args):
        raise ValueError("capture requires contiguous tensors on one CUDA device")
    references = [checked_call(baseline, sample) for sample in (args, alternate)]
    for sample, expected in zip((args, alternate), references):
        compare_result(expected, checked_call(fn, sample), timing)
    current = torch.cuda.current_stream(args[0].device)
    current.synchronize()
    start = perf_counter()
    before = torch.cuda.memory_allocated()
    stream = torch.cuda.Stream(device=args[0].device)
    graph = torch.cuda.CUDAGraph()
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        static = tuple(x.clone() for x in args)
        for _ in range(3):
            fn(*static)
        stream.synchronize()
        with torch.cuda.graph(graph, stream=stream):
            output = fn(*static)
        stream.synchronize()
    current.wait_stream(stream)
    setup = dict(capture_ms=(perf_counter()-start)*1000, allocated_bytes=torch.cuda.memory_allocated()-before)

    def replay(*_):
        graph.replay()
        return output

    def update(*sample):
        for dst, src in zip(static, sample, strict=True):
            dst.copy_(src)
        return replay()

    errors = []
    for reference, sample in zip((*references, references[0]), (args, alternate, args)):
        actual, value = checked_call(update, sample, retain=True)
        errors.append(compare_result(reference, actual, timing)["max_abs_error"])
        if len(errors) == 1:
            first = value.clone()
        elif len(errors) == 2 and torch.equal(first, value):
            raise OutputMismatch("stale", "replay did not respond to changed inputs")
    return {"graph": replay, "graph_copy": update}, dict(setup, errors=errors)
