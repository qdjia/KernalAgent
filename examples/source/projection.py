import torch


def transform(a, b, bias):
    projected = a @ b
    shifted = projected + bias
    return shifted * torch.sigmoid(shifted)
