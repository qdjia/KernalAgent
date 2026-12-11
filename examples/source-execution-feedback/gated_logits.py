import torch


def gated_logits(scores):
    scores = scores.float()
    confidence = torch.tanh(scores)
    return confidence.square() * scores
