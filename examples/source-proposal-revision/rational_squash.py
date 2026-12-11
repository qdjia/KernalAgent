import torch


def rational_squash(x):
    return x / (1.0 + x.abs())
