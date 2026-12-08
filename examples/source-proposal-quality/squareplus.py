import torch


def squareplus(x):
    return 0.5 * (x + torch.sqrt(x * x + 4.0))
