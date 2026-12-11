import torch


def normalized_blend(signal, residual):
    signal = signal.float()
    residual = residual.float()
    numerator = signal + residual
    denominator = torch.clamp(torch.abs(signal) + 1.0, min=1.0)
    return numerator / denominator
