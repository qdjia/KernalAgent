# https://github.com/pytorch/pytorch/blob/v2.11.0/torch/nn/functional.py#L1799
import torch


def relu6(x):
    return torch.nn.functional.relu6(x)
