import torch


def centered_energy(x):
    signal = x + 64.0
    centered = signal - signal.mean(dim=-1, keepdim=True)
    return centered.square().mean(dim=-1)
