"""Resumable checkpoint save and load utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import torch

from autolog.model.model import AutoLogR1
from autolog.training.scheduler import CosineWarmupScheduler


def save_checkpoint(
    path: Union[str, Path],
    *,
    model: AutoLogR1,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[CosineWarmupScheduler] = None,
    step: int = 0,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Persist full resumable training state to disk."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "step": int(step),
        "model_config": model.config.to_dict(),
        "model_state_dict": model.state_dict(),
        "torch_rng_state": torch.get_rng_state(),
        "numpy_rng_state": np.random.get_state(),
        "extra": dict(extra or {}),
    }
    if torch.cuda.is_available():
        payload["cuda_rng_state"] = torch.cuda.get_rng_state()
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()

    torch.save(payload, out)
    return out


def load_checkpoint(
    path: Union[str, Path],
    *,
    model: AutoLogR1,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[CosineWarmupScheduler] = None,
    map_location: Union[str, torch.device] = "cpu",
    restore_rng: bool = False,
) -> Dict[str, Any]:
    """Restore model (and optionally optimizer, scheduler, and RNG states) from a checkpoint."""
    ckpt = torch.load(Path(path), map_location=map_location, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if restore_rng:
        if "torch_rng_state" in ckpt:
            torch.set_rng_state(ckpt["torch_rng_state"].cpu())
        if "numpy_rng_state" in ckpt:
            np.random.set_state(ckpt["numpy_rng_state"])
        if torch.cuda.is_available() and "cuda_rng_state" in ckpt:
            torch.cuda.set_rng_state(ckpt["cuda_rng_state"].cpu())

    return {
        "step": int(ckpt.get("step", 0)),
        "model_config": ckpt.get("model_config", {}),
        "extra": ckpt.get("extra", {}),
    }
