import torch


def probabilities(logits):
    shifted = logits - logits.amax(dim=-1, keepdim=True)
    weights = shifted.exp()
    normalized = weights / weights.sum(dim=-1, keepdim=True)
    return normalized
