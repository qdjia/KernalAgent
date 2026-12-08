import torch


def gated_activation(x, up):
    gate = x * torch.sigmoid(x)
    return gate * up
