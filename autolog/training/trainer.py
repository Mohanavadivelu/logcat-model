"""Causal language-model training loop with BF16 autocast, grad accumulation, and validation."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple, Union

import torch
from torch.utils.data import DataLoader, Dataset

from autolog.model.model import AutoLogR1
from autolog.training.checkpoint import load_checkpoint, save_checkpoint
from autolog.training.optimizer import build_adamw
from autolog.training.scheduler import CosineWarmupScheduler


@dataclass
class TrainConfig:
    max_steps: int = 50
    micro_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    weight_decay: float = 0.1
    betas: Tuple[float, float] = (0.9, 0.95)
    warmup_ratio: float = 0.05
    max_grad_norm: float = 1.0
    dtype: str = "bf16"  # "bf16" | "fp16" | "fp32"
    device: str = "auto"  # "auto" | "cuda" | "cpu"
    eval_interval: int = 25
    checkpoint_interval: int = 50
    log_interval: int = 0
    output_dir: Optional[str] = None
    seed: int = 42


@dataclass
class TrainResult:
    steps_completed: int
    loss_history: List[float] = field(default_factory=list)
    val_loss_history: List[Tuple[int, float, float]] = field(default_factory=list)  # (step, loss, ppl)
    tokens_per_sec: float = 0.0
    peak_vram_mb: float = 0.0
    last_checkpoint: Optional[Path] = None


def resolve_device(device_pref: str) -> torch.device:
    if device_pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_pref)


def _autocast_ctx(device: torch.device, dtype_name: str):
    if device.type != "cuda" or dtype_name == "fp32":
        return nullcontext()
    if dtype_name == "bf16":
        if torch.cuda.is_bf16_supported():
            return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        return torch.amp.autocast(device_type="cuda", dtype=torch.float16)
    if dtype_name == "fp16":
        return torch.amp.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


class Trainer:
    """Single-device causal LM trainer supporting gradient accumulation, eval, and checkpointing."""

    def __init__(
        self,
        model: AutoLogR1,
        train_dataset: Dataset,
        config: TrainConfig,
        *,
        val_dataset: Optional[Dataset] = None,
    ) -> None:
        torch.manual_seed(config.seed)
        self.device = resolve_device(config.device)
        self.config = config
        self.model = model.to(self.device)
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset

        self.optimizer = build_adamw(
            self.model,
            learning_rate=config.learning_rate,
            weight_decay=config.weight_decay,
            betas=config.betas,
        )
        warmup_steps = int(round(config.max_steps * config.warmup_ratio))
        self.scheduler = CosineWarmupScheduler(
            self.optimizer,
            max_steps=config.max_steps,
            warmup_steps=warmup_steps,
            peak_lr=config.learning_rate,
            min_lr=config.min_learning_rate,
        )
        self.step = 0

    def resume(self, checkpoint_path: Union[str, Path]) -> int:
        meta = load_checkpoint(
            checkpoint_path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            map_location=self.device,
            restore_rng=True,
        )
        self.step = meta["step"]
        return self.step

    @torch.no_grad()
    def evaluate(self, max_batches: Optional[int] = None) -> Tuple[float, float]:
        if self.val_dataset is None or len(self.val_dataset) == 0:
            return float("nan"), float("nan")

        self.model.eval()
        loader = DataLoader(self.val_dataset, batch_size=self.config.micro_batch_size, shuffle=False)
        losses: List[float] = []
        for idx, (inp, tgt) in enumerate(loader):
            if max_batches is not None and idx >= max_batches:
                break
            inp = inp.to(self.device, non_blocking=True)
            tgt = tgt.to(self.device, non_blocking=True)
            with _autocast_ctx(self.device, self.config.dtype):
                loss = self.model.compute_loss(inp, tgt)
            losses.append(float(loss.item()))

        self.model.train()
        mean_loss = sum(losses) / max(1, len(losses))
        ppl = math.exp(min(mean_loss, 20.0))
        return mean_loss, ppl

    def train(self) -> TrainResult:
        if len(self.train_dataset) == 0:
            raise ValueError("train_dataset is empty")

        self.model.train()
        loader = DataLoader(
            self.train_dataset,
            batch_size=self.config.micro_batch_size,
            shuffle=True,
            drop_last=False,
        )
        data_iter = iter(loader)

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        result = TrainResult(steps_completed=self.step)
        total_tokens = 0
        start_time = time.perf_counter()

        while self.step < self.config.max_steps:
            self.optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0

            for _ in range(self.config.gradient_accumulation_steps):
                try:
                    inp, tgt = next(data_iter)
                except StopIteration:
                    data_iter = iter(loader)
                    inp, tgt = next(data_iter)

                inp = inp.to(self.device, non_blocking=True)
                tgt = tgt.to(self.device, non_blocking=True)
                total_tokens += int(inp.numel())

                with _autocast_ctx(self.device, self.config.dtype):
                    loss = self.model.compute_loss(inp, tgt)
                    scaled_loss = loss / float(self.config.gradient_accumulation_steps)
                scaled_loss.backward()
                step_loss += float(scaled_loss.item())

            if self.config.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)

            self.optimizer.step()
            self.scheduler.step()
            self.step += 1
            result.loss_history.append(step_loss)
            result.steps_completed = self.step

            if self.config.log_interval > 0 and (
                self.step % self.config.log_interval == 0 or self.step == 1 or self.step == self.config.max_steps
            ):
                lr_now = self.optimizer.param_groups[0]["lr"]
                print(
                    f"[step {self.step}/{self.config.max_steps}] loss={step_loss:.4f} lr={lr_now:.2e}",
                    flush=True,
                )

            if self.val_dataset is not None and (
                self.step % self.config.eval_interval == 0 or self.step == self.config.max_steps
            ):
                val_loss, val_ppl = self.evaluate()
                result.val_loss_history.append((self.step, val_loss, val_ppl))

            if self.config.output_dir and (
                self.step % self.config.checkpoint_interval == 0
                or self.step == self.config.max_steps
            ):
                ckpt_path = Path(self.config.output_dir) / f"ckpt_step_{self.step}.pt"
                result.last_checkpoint = save_checkpoint(
                    ckpt_path,
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    step=self.step,
                    extra={"last_loss": step_loss},
                )

        elapsed = max(1e-6, time.perf_counter() - start_time)
        result.tokens_per_sec = total_tokens / elapsed
        if self.device.type == "cuda":
            result.peak_vram_mb = torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0)
        return result
