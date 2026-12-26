"""Direct JIT execution. Triton is optional even when reading a dispatch record."""
from time import perf_counter

from kernelagent.optimization import reduction
from kernelagent.optimization.fusion import CONFIG


def symbol(candidate_id):
    if candidate_id.startswith("triton-"):
        return "_ka_" + candidate_id.removeprefix("triton-")


def launch_block(name):
    # Older symbols contain only the hexadecimal program digest.
    _, marker, suffix = name.removeprefix("_ka_").rpartition("_b")
    return int(suffix) if marker else None


def row_anchor(name):
    _, marker, index = name.rpartition("_r")
    return int(index) if marker else None


class Direct:
    """Observe the generated wrapper's real non-warmup launches, including timed calls."""

    def __init__(self, fn, name):
        self.fn = fn
        self.calls = 0
        self.cached = []  # no FX graphs
        self.hashes = set()
        self.expected = None
        self.mismatch = False
        self.kernel = fn.__globals__[name]
        block = launch_block(name)
        self.anchor = row_anchor(name)
        self.block = CONFIG["block"] if block is None else block
        run = type(self.kernel).run

        def observe(*args, **kwargs):
            if self.anchor is None:
                matches = args[-1] == self.block
            else:
                rows, width = args[self.anchor].shape
                matches = (kwargs["grid"] == (rows,) and args[-2:] == (width, 1 << (width - 1).bit_length())
                           and kwargs["num_warps"] == reduction.WARPS)
            if not matches or kwargs["enable_fp_fusion"]:
                self.mismatch = True
                raise RuntimeError("Triton launch differs from frozen schedule")
            binary = run(self.kernel, *args, **kwargs)
            if not kwargs["warmup"]:
                if binary.name != name:
                    self.mismatch = True
                    raise RuntimeError("Triton symbol differs from frozen schedule")
                self.calls += 1
                self.hashes.add(binary.hash)
                self.last_binary = binary.hash
                if self.expected and binary.hash != self.expected:
                    self.mismatch = True
            return binary

        self.kernel.run = observe

    @property
    def graphs(self):
        return len(self.hashes)

    def warmup(self, args):
        from triton import knobs
        from triton.compiler.errors import CompilationError

        prepare = "_prepare_" if self.fn.__name__ == "_prepare" else "_prepare"
        out, n, grid = self.fn.__globals__[prepare](*args)
        options = {}
        schedule = {}
        if self.anchor is not None:
            schedule = reduction.schedule(args[self.anchor].shape)
            self.block = schedule["block"]
            options["num_warps"] = schedule["num_warps"]
        hits = []
        previous = knobs.compilation.listener
        start = perf_counter()
        try:
            knobs.compilation.listener = lambda **kw: hits.append(kw["cache_hit"])
            binary = self.kernel.warmup(*args, out, n, self.block, grid=grid, enable_fp_fusion=False, **options)
        except CompilationError as exc:
            raise RuntimeError("Triton compilation failed") from exc
        finally:
            knobs.compilation.listener = previous
        return dict(jit_ms=(perf_counter() - start) * 1000, binary=binary.hash, **schedule,
                    cache="memory" if not hits else "disk" if all(hits) else "compiled")
