import torch


def masked_attention(query, key, value, mask):
    scores = (query @ key.transpose(-2, -1)) * 0.125
    masked = scores.masked_fill(mask, -10000.0)
    probabilities = torch.softmax(masked, dim=-1)
    return probabilities @ value
