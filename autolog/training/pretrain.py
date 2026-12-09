"""CLI entrypoint for AutoLog-R1 causal LM pretraining and local v0.1 smoke test."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence
import yaml

from autolog.data.dataset_builder import (
    build_starter_corpus_samples,
    serialize_diagnostic_prompt,
)
from autolog.data.sequence_packer import PackedCausalDataset, pack_token_sequences
from autolog.inference.diagnostic_pipeline import HybridDiagnosticPipeline
from autolog.model.config import AutoLogConfig
from autolog.model.model import AutoLogR1
from autolog.training.checkpoint import load_checkpoint
from autolog.training.trainer import TrainConfig, Trainer
from tokenizer.train_tokenizer import train_bpe_tokenizer


def run_smoke_test(
    *,
    model_config_path: str = "configs/model/autolog_50m.yaml",
    train_config_path: str = "configs/training/smoke_test.yaml",
    output_dir: str = "checkpoints/smoke_test",
    max_steps: Optional[int] = None,
) -> dict:
    """Execute the full v0.1 Definition-of-Done pipeline locally."""
    model_cfg = AutoLogConfig.from_yaml(model_config_path)
    raw_train = yaml.safe_load(Path(train_config_path).read_text(encoding="utf-8"))
    t_cfg = raw_train["training"]
    o_cfg = raw_train["optimizer"]
    model_cfg.gradient_checkpointing = bool(t_cfg.get("gradient_checkpointing", True))

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. Build starter corpus & train tokenizer
    samples = build_starter_corpus_samples()
    prompts = [serialize_diagnostic_prompt(s, include_target=True) for s in samples]
    tokenizer = train_bpe_tokenizer(
        prompts * 12,
        vocab_size=min(model_cfg.vocab_size, 2048),
        min_frequency=2,
        output_path=out_path / "tokenizer.json",
    )

    # 2. Pack sequences into train/val datasets
    seq_len = int(t_cfg.get("seq_len", 512))
    encoded_train = [tokenizer.encode(p) for p in prompts * 24]
    encoded_val = [tokenizer.encode(p) for p in prompts * 4]
    train_blocks = pack_token_sequences(encoded_train, seq_len=seq_len, eos_id=tokenizer.eos_id)
    val_blocks = pack_token_sequences(encoded_val, seq_len=seq_len, eos_id=tokenizer.eos_id)
    train_ds = PackedCausalDataset(train_blocks, as_torch=True)
    val_ds = PackedCausalDataset(val_blocks, as_torch=True)

    # 3. Initialize 50M model from random weights
    model = AutoLogR1(model_cfg)
    param_count = model.num_parameters()

    # 4. Run training with decreasing loss, validation, and checkpoint save
    steps = max_steps if max_steps is not None else min(int(t_cfg.get("max_steps", 20)), 20)
    train_cfg = TrainConfig(
        max_steps=steps,
        micro_batch_size=int(t_cfg.get("micro_batch_size", 2)),
        gradient_accumulation_steps=int(t_cfg.get("gradient_accumulation_steps", 4)),
        learning_rate=float(o_cfg.get("learning_rate", 3e-4)),
        min_learning_rate=float(o_cfg.get("min_learning_rate", 3e-5)),
        weight_decay=float(o_cfg.get("weight_decay", 0.1)),
        warmup_ratio=float(o_cfg.get("warmup_ratio", 0.05)),
        max_grad_norm=float(o_cfg.get("max_grad_norm", 1.0)),
        dtype=str(t_cfg.get("dtype", "bf16")),
        device=str(t_cfg.get("device", "auto")),
        eval_interval=max(1, steps // 2),
        checkpoint_interval=steps,
        log_interval=1,
        output_dir=str(out_path),
        seed=int(t_cfg.get("seed", 42)),
    )
    trainer = Trainer(model, train_ds, train_cfg, val_dataset=val_ds)
    res = trainer.train()
    device = trainer.device

    # Free training memory before reloading checkpoint on constrained GPUs
    del trainer, model
    import torch

    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 5. Reload checkpoint into a fresh model instance and run hybrid diagnostic pipeline
    reloaded_model = AutoLogR1(model_cfg).to(device)
    assert res.last_checkpoint is not None
    load_checkpoint(res.last_checkpoint, model=reloaded_model, map_location=device)

    pipeline = HybridDiagnosticPipeline.from_profile(
        "android-automotive", model=reloaded_model, tokenizer=tokenizer
    )
    sample_lines = [
        "[+0ms] I DCSM: Bluetooth discovery started",
        "[+1000ms] I Bluetooth: Device discovered A4:5E:60:11:22:33",
        "[+2000ms] I Bluetooth: Pairing initiated A4:5E:60:11:22:33",
        "[+17000ms] E Bluetooth: Pairing timeout A4:5E:60:11:22:33",
    ]
    analysis = pipeline.analyze_lines(sample_lines, android_api=34, software_version="HU_5.2.1", max_new_tokens=32)

    return {
        "device": str(device),
        "model_name": model_cfg.name,
        "num_parameters": param_count,
        "steps_completed": res.steps_completed,
        "initial_loss": round(res.loss_history[0], 4),
        "final_loss": round(res.loss_history[-1], 4),
        "val_history": [(s, round(l, 4), round(p, 2)) for s, l, p in res.val_loss_history],
        "tokens_per_sec": round(res.tokens_per_sec, 1),
        "peak_vram_mb": round(res.peak_vram_mb, 1),
        "checkpoint": str(res.last_checkpoint),
        "diagnostic_status": analysis.report.status,
        "diagnostic_use_case": analysis.report.use_case,
        "validation_status": analysis.report.validation.status,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="AutoLog-R1 pretraining and smoke test CLI.")
    parser.add_argument("--smoke-test", action="store_true", help="Run local v0.1 50M smoke test.")
    parser.add_argument("--model-config", default="configs/model/autolog_50m.yaml")
    parser.add_argument("--train-config", default="configs/training/smoke_test.yaml")
    parser.add_argument("--output-dir", default="checkpoints/smoke_test")
    parser.add_argument("--max-steps", type=int, default=12)
    args = parser.parse_args(argv)

    if args.smoke_test:
        summary = run_smoke_test(
            model_config_path=args.model_config,
            train_config_path=args.train_config,
            output_dir=args.output_dir,
            max_steps=args.max_steps,
        )
        print(json.dumps(summary, indent=2))
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
