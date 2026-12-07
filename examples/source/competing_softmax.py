import torch


def competing_softmax(primary, secondary):
    primary_shifted = primary - primary.amax(dim=-1, keepdim=True)
    primary_exp = primary_shifted.exp()
    primary_probs = primary_exp / primary_exp.sum(dim=-1, keepdim=True)

    secondary_shifted = secondary - secondary.amax(dim=-1, keepdim=True)
    secondary_exp = secondary_shifted.exp()
    secondary_probs = secondary_exp / secondary_exp.sum(dim=-1, keepdim=True)
    return primary_probs, secondary_probs
