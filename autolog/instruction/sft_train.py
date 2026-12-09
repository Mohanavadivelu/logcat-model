"""Supervised Fine-Tuning (SFT) trainer for structured Android diagnostic outputs."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from functools import partial
import json
import math
from pathlib import Path
import time
from typing import List, Optional, Sequence, Tuple

import torch
from torch.utils.data import DataLoader

from autolog.data.dataset_builder import (
    IGNORE_INDEX,
    build_starter_corpus_samples,
    load_jsonl_samples,
)
from autolog.instruction.sft_dataset import SFTDiagnosticDataset, collate_sft_batch
from autolog.model.config import AutoLogConfig
from autolog.model.model import AutoLogR1
from autolog.training.checkpoint import load_checkpoint, save_checkpoint
from autolog.training.optimizer import build_adamw
from autolog.training.scheduler import CosineWarmupScheduler
from autolog.training.trainer import _autocast_ctx, resolve_device
from tokenizer.tokenizer_utils import AutoLogTokenizer


@dataclass
class SFTConfig:
    max_steps: int = 30
    micro_batch_size: int = 2
    gradient_accumulation_steps: int = 2
    max_seq_len: int = 512
    learning_rate: float = 5e-5
    min_learning_rate: float = 5e-6
    weight_decay: float = 0.01
    betas: Tuple[float, float] = (0.9, 0.95)
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    dtype: str = "bf16"
    device: str = "auto"
    eval_interval: int = 10
    checkpoint_interval: int = 30
    log_interval: int = 0
    output_dir: Optional[str] = None
    seed: int = 42


@dataclass
class SFTResult:
    steps_completed: int
    loss_history: List[float] = field(default_factory=list)
    val_loss_history: List[Tuple[int, float, float]] = field(default_factory=list)
    last_checkpoint: Optional[Path] = None
    elapsed_sec: float = 0.0


class SFTTrainer:
    """Fine-tunes AutoLogR1 on diagnostic SFT samples with prompt-token loss masking."""

    def __init__(
        self,
        model: AutoLogR1,
        train_dataset: SFTDiagnosticDataset,
        config: SFTConfig,
        *,
        val_dataset: Optional[SFTDiagnosticDataset] = None,
    ) -> None:
        torch.manual_seed(config.seed)
        self.device = resolve_device(config.device)
        self.config = config
        self.model = model.to(self.device)
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.pad_id = train_dataset.tokenizer.pad_id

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

    @torch.no_grad()
    def evaluate(self) -> Tuple[float, float]:
        if self.val_dataset is None or len(self.val_dataset) == 0:
            return float("nan"), float("nan")

        self.model.eval()
        collate = partial(collate_sft_batch, pad_id=self.pad_id)
        loader = DataLoader(
            self.val_dataset,
            batch_size=self.config.micro_batch_size,
            shuffle=False,
            collate_fn=collate,
        )
        losses: List[float] = []
        for inp, lbl, mask in loader:
            inp = inp.to(self.device, non_blocking=True)
            lbl = lbl.to(self.device, non_blocking=True)
            mask = mask.to(self.device, non_blocking=True)
            with _autocast_ctx(self.device, self.config.dtype):
                loss = self.model.compute_loss(
                    inp, lbl, attention_mask=mask, ignore_index=IGNORE_INDEX
                )
            losses.append(float(loss.item()))
        self.model.train()
        mean_loss = sum(losses) / max(1, len(losses))
        return mean_loss, math.exp(min(mean_loss, 20.0))

    def train(self) -> SFTResult:
        if len(self.train_dataset) == 0:
            raise ValueError("train_dataset is empty")

        self.model.train()
        collate = partial(collate_sft_batch, pad_id=self.pad_id)
        loader = DataLoader(
            self.train_dataset,
            batch_size=self.config.micro_batch_size,
            shuffle=True,
            collate_fn=collate,
        )
        data_iter = iter(loader)
        result = SFTResult(steps_completed=self.step)
        t0 = time.perf_counter()

        while self.step < self.config.max_steps:
            self.optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0

            for _ in range(self.config.gradient_accumulation_steps):
                try:
                    inp, lbl, mask = next(data_iter)
                except StopIteration:
                    data_iter = iter(loader)
                    inp, lbl, mask = next(data_iter)

                inp = inp.to(self.device, non_blocking=True)
                lbl = lbl.to(self.device, non_blocking=True)
                mask = mask.to(self.device, non_blocking=True)

                with _autocast_ctx(self.device, self.config.dtype):
                    loss = self.model.compute_loss(
                        inp, lbl, attention_mask=mask, ignore_index=IGNORE_INDEX
                    )
                    scaled = loss / float(self.config.gradient_accumulation_steps)
                scaled.backward()
                step_loss += float(scaled.item())

            if self.config.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)

            self.optimizer.step()
            self.scheduler.step()
            self.step += 1
            result.loss_history.append(step_loss)
            result.steps_completed = self.step

            if self.config.log_interval > 0 and (
                self.step % self.config.log_interval == 0
                or self.step == 1
                or self.step == self.config.max_steps
            ):
                lr_now = self.optimizer.param_groups[0]["lr"]
                print(f"[sft step {self.step}/{self.config.max_steps}] loss={step_loss:.4f} lr={lr_now:.2e}", flush=True)

            if self.val_dataset is not None and (
                self.step % self.config.eval_interval == 0 or self.step == self.config.max_steps
            ):
                vloss, vppl = self.evaluate()
                result.val_loss_history.append((self.step, vloss, vppl))

            if self.config.output_dir and (
                self.step % self.config.checkpoint_interval == 0
                or self.step == self.config.max_steps
            ):
                ckpt_path = Path(self.config.output_dir) / f"sft_step_{self.step}.pt"
                result.last_checkpoint = save_checkpoint(
                    ckpt_path,
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    step=self.step,
                    extra={"stage": "instruct", "last_loss": step_loss},
                )

        result.elapsed_sec = time.perf_counter() - t0
        return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run diagnostic SFT training for AutoLog-R1.")
    parser.add_argument("--model-config", default="configs/model/autolog_50m.yaml")
    parser.add_argument("--tokenizer", required=True, help="Path to trained tokenizer.json")
    parser.add_argument("--train-jsonl", help="Path to SFT JSONL (defaults to starter fixtures if omitted)")
    parser.add_argument("--init-checkpoint", help="Optional pretrained checkpoint to initialize from")
    parser.add_argument("--output-dir", default="checkpoints/sft")
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    tok = AutoLogTokenizer.load(args.tokenizer)
    samples = load_jsonl_samples(args.train_jsonl) if args.train_jsonl else build_starter_corpus_samples()
    cfg = AutoLogConfig.from_yaml(args.model_config)
    cfg.gradient_checkpointing = True
    model = AutoLogR1(cfg)
    if args.init_checkpoint:
        load_checkpoint(args.init_checkpoint, model=model, map_location="cpu")

    ds = SFTDiagnosticDataset(samples, tok, max_seq_len=512)
    sft_cfg = SFTConfig(
        max_steps=args.max_steps,
        learning_rate=args.lr,
        min_learning_rate=args.lr * 0.1,
        device=args.device,
        output_dir=args.output_dir,
        log_interval=1,
    )
    trainer = SFTTrainer(model, ds, sft_cfg, val_dataset=ds)
    res = trainer.train()
    print(
        json.dumps(
            {
                "steps_completed": res.steps_completed,
                "initial_loss": round(res.loss_history[0], 4),
                "final_loss": round(res.loss_history[-1], 4),
                "checkpoint": str(res.last_checkpoint),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
