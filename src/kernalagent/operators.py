from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .attention_input import BACKENDS, DEFAULT

if TYPE_CHECKING:
    from torch import Tensor

LAYER_NORM_EPS = 1e-5


@dataclass(frozen=True)
class Operator:
    implementations: Callable[[Any], tuple[Callable[..., "Tensor"], Callable[..., "Tensor"]]]
    source: str
    input_shapes: Callable[[tuple[int, ...]], tuple[tuple[int, ...], ...]]
    parameters: dict[str, Any]
    aliases: str
    absolute_tolerances: dict[str, float]
    optimized: dict[str, Callable] = field(default_factory=dict)
    builtin_ids: tuple[str, ...] = ("torch_builtin", "torch_eager")


def prepare_nvrtc_softmax(torch, inputs):
    from .nvrtc_softmax import prepare

    return prepare(torch, inputs)


def softmax_implementations(torch):
    def reference(inputs):
        return torch.softmax(inputs, dim=-1)

    def candidate(inputs):
        values = inputs.float()
        exponentials = (values - values.amax(dim=-1, keepdim=True)).exp()
        return (exponentials / exponentials.sum(dim=-1, keepdim=True)).to(inputs.dtype)

    return reference, candidate


def layernorm_implementations(torch):
    def reference(inputs):
        return torch.nn.functional.layer_norm(inputs, inputs.shape[-1:], eps=LAYER_NORM_EPS)

    def candidate(inputs):
        values = inputs.float()
        variance, mean = torch.var_mean(values, dim=-1, correction=0, keepdim=True)
        return ((values - mean) * torch.rsqrt(variance + LAYER_NORM_EPS)).to(inputs.dtype)

    return reference, candidate


def matmul_implementations(torch):
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

    def candidate(left, right):
        return torch.einsum("mk,kn->mn", left, right)

    return torch.mm, candidate


def matmul_shapes(shape: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    if len(shape) != 3:
        raise ValueError("matmul shape must be [M, K, N]")
    rows, inner, columns = shape
    return (rows, inner), (inner, columns)


def attention_shapes(shape):
    if len(shape) != 4:
        raise ValueError("attention query shape must be [batch, query heads, query length, head dimension]")
    return (shape,)


def sdpa_implementations(torch):
    return (torch.nn.functional.scaled_dot_product_attention,) * 2


REGISTRY = {
    "attention": Operator(
        sdpa_implementations, "PyTorch SDPA", attention_shapes, {"axis": None},
        r"attention|sdpa|注意力", {}, builtin_ids=(DEFAULT, *BACKENDS),
    ),
    "softmax": Operator(
        softmax_implementations,
        "torch.softmax",
        lambda shape: (shape,),
        {"axis": -1},
        r"softmax",
        {},
        {"nvrtc_fused": prepare_nvrtc_softmax},
    ),
    "matmul": Operator(
        matmul_implementations,
        "torch.mm",
        matmul_shapes,
        {"axis": None, "float32_matmul_precision": "highest", "reduced_precision_reduction": False},
        r"matmul|gemm|矩阵乘法",
        {"float32": 1e-5, "float16": 1e-3, "bfloat16": 8e-3},
    ),
    "layernorm": Operator(
        layernorm_implementations,
        "torch.nn.functional.layer_norm",
        lambda shape: (shape,),
        {"axis": -1, "eps": LAYER_NORM_EPS, "affine": False},
        r"layer[\s_-]*norm|层归一化",
        {"float32": 1e-5, "float16": 1e-3, "bfloat16": 8e-3},
    ),
}
