import torch


def l1_distance(left, right):
    delta = left - right
    absolute = torch.maximum(delta, -delta)
    return absolute.sum(dim=-1)
