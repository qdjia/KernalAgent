import torch


def logit_softcap(logits):
    scaled = logits.float() / 20.0
    return torch.tanh(scaled) * 20.0
