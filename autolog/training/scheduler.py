"""Linear-warmup + cosine-decay learning-rate scheduler."""

from __future__ import annotations

import math
from typing import Any, Dict

import torch


class CosineWarmupScheduler:
    """Step-based linear warmup followed by cosine decay to min_lr."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        max_steps: int,
        warmup_steps: int,
        peak_lr: float,
        min_lr: float,
    ) -> None:
        self.optimizer = optimizer
        self.max_steps = max(1, int(max_steps))
        self.warmup_steps = max(0, int(warmup_steps))
        self.peak_lr = float(peak_lr)
        self.min_lr = float(min_lr)
        self.current_step = 0
        self._apply_lr(self.get_lr(0))

    def get_lr(self, step: int) -> float:
        if self.warmup_steps > 0 and step < self.warmup_steps:
            return self.peak_lr * float(step + 1) / float(self.warmup_steps)
        if step >= self.max_steps:
            return self.min_lr
        decay_steps = max(1, self.max_steps - self.warmup_steps)
        progress = float(step - self.warmup_steps) / float(decay_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr + (self.peak_lr - self.min_lr) * cosine

    def _apply_lr(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def step(self) -> float:
        self.current_step += 1
        lr = self.get_lr(self.current_step)
        self._apply_lr(lr)
        return lr

    def state_dict(self) -> Dict[str, Any]:
        return {
            "current_step": self.current_step,
            "max_steps": self.max_steps,
            "warmup_steps": self.warmup_steps,
            "peak_lr": self.peak_lr,
            "min_lr": self.min_lr,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.current_step = int(state["current_step"])
        self._apply_lr(self.get_lr(self.current_step))
