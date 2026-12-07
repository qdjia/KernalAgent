import torch


def unmasked_attention(query, key, value):
    scores = (query @ key.transpose(-2, -1)) * 0.125
    probabilities = torch.softmax(scores, dim=-1)
    return probabilities @ value
