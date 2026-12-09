"""Scratch weight initialization for AutoLog-R1."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def init_autolog_weights(model: nn.Module, n_layers: int, std: float = 0.02) -> None:
    """Initialize Linear/Embedding weights with N(0, std^2) and depth-scaled residual projections."""
    residual_std = std / math.sqrt(2.0 * max(1, n_layers))

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            if name.endswith("o_proj") or name.endswith("down_proj"):
                nn.init.normal_(module.weight, mean=0.0, std=residual_std)
            else:
                nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)
