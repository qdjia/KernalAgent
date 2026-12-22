"""Reference only. Equal-shape contiguous FP32 or FP16 CUDA inputs on one device."""

import triton
import triton.language as tl


@triton.jit
def fused(x, residual, out, n, block: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    mask = index < n
    value = tl.load(x + index, mask, other=0.).to(tl.float32)
    skip = tl.load(residual + index, mask, other=0.).to(tl.float32)
    tl.store(out + index, tl.sigmoid(value) * value + skip, mask)
