import torch


def residual_update(base, delta, gain):
    updated = delta * gain
    return base + updated
