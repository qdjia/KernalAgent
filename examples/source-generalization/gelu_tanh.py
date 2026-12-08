# Adapted from Transformers v4.57.6 NewGELUActivation.forward (Apache-2.0).
# https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/activations.py#L62
import math

import torch


def gelu_tanh(x):
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))
