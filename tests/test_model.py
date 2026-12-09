"""Unit tests for AutoLogR1 architecture, causal masking, training loop, and checkpointing."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from autolog.data import (
    PackedCausalDataset,
    build_starter_corpus_samples,
    pack_token_sequences,
    serialize_diagnostic_prompt,
)
from autolog.inference import HybridDiagnosticPipeline, generate_tokens
from autolog.model import AutoLogConfig, AutoLogR1
from autolog.training import (
    CosineWarmupScheduler,
    TrainConfig,
    Trainer,
    build_adamw,
    load_checkpoint,
    save_checkpoint,
)
from tokenizer import train_bpe_tokenizer


REPO_ROOT = Path(__file__).resolve().parent.parent


class TestAutoLogModel(unittest.TestCase):
    def test_50m_yaml_parameter_count(self) -> None:
        cfg = AutoLogConfig.from_yaml(REPO_ROOT / "configs/model/autolog_50m.yaml")
        model = AutoLogR1(cfg)
        n_params = model.num_parameters()
        # 32K*512 tied embeddings (16.38M) + 8 layers (~25.7M) ~= 42.1M parameters
        self.assertGreater(n_params, 40_000_000)
        self.assertLess(n_params, 55_000_000)
        self.assertIs(model.lm_head.weight, model.tok_embeddings.weight)

    def test_forward_shapes_and_strict_causal_masking(self) -> None:
        torch.manual_seed(0)
        cfg = AutoLogConfig(
            name="tiny-test",
            vocab_size=256,
            max_seq_len=32,
            n_layers=2,
            n_heads=4,
            hidden_size=64,
            intermediate_size=128,
            tie_embeddings=True,
            dropout=0.0,
        )
        model = AutoLogR1(cfg)
        model.eval()

        x1 = torch.randint(0, cfg.vocab_size, (2, 12))
        x2 = x1.clone()
        # Mutate strictly future tokens at positions >= 6
        x2[:, 6:] = (x2[:, 6:] + 13) % cfg.vocab_size

        with torch.no_grad():
            y1 = model(x1)
            y2 = model(x2)

        self.assertEqual(tuple(y1.shape), (2, 12, cfg.vocab_size))
        # Logits at positions 0..5 MUST be identical regardless of future tokens 6..11
        self.assertTrue(torch.allclose(y1[:, :6, :], y2[:, :6, :], atol=1e-5))
        # Future positions should differ
        self.assertFalse(torch.allclose(y1[:, 6:, :], y2[:, 6:, :], atol=1e-5))

    def test_padding_attention_mask_has_no_nans_and_backward_works(self) -> None:
        torch.manual_seed(1)
        cfg = AutoLogConfig(
            vocab_size=128,
            max_seq_len=32,
            n_layers=2,
            n_heads=4,
            hidden_size=64,
            intermediate_size=128,
            gradient_checkpointing=True,
        )
        model = AutoLogR1(cfg)
        model.train()

        input_ids = torch.randint(1, 128, (2, 10))
        targets = torch.randint(1, 128, (2, 10))
        mask = torch.tensor(
            [[1, 1, 1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]],
            dtype=torch.long,
        )
        targets[0, 6:] = -100

        loss = model.compute_loss(input_ids, targets, attention_mask=mask)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
        self.assertTrue(len(grad_norms) > 0)
        self.assertTrue(all(np.isfinite(g) for g in grad_norms))


class TestTrainingCheckpointingAndInference(unittest.TestCase):
    def test_tiny_train_decreasing_loss_resume_and_hybrid_inference(self) -> None:
        samples = build_starter_corpus_samples()
        prompts = [serialize_diagnostic_prompt(s, include_target=True) for s in samples]
        tok = train_bpe_tokenizer(prompts * 6, vocab_size=512, min_frequency=2)

        encoded = [tok.encode(p) for p in prompts * 8]
        blocks = pack_token_sequences(encoded, seq_len=32, eos_id=tok.eos_id)
        train_ds = PackedCausalDataset(blocks, as_torch=True)
        val_ds = PackedCausalDataset(blocks[:2], as_torch=True)

        cfg = AutoLogConfig(
            name="tiny-smoke",
            vocab_size=tok.vocab_size,
            max_seq_len=64,
            n_layers=2,
            n_heads=4,
            hidden_size=64,
            intermediate_size=128,
            tie_embeddings=True,
            dropout=0.0,
        )
        model = AutoLogR1(cfg)

        with tempfile.TemporaryDirectory() as tmpdir:
            t_cfg = TrainConfig(
                max_steps=16,
                micro_batch_size=2,
                gradient_accumulation_steps=1,
                learning_rate=3e-3,
                min_learning_rate=3e-4,
                warmup_ratio=0.1,
                dtype="fp32",
                device="cpu",
                eval_interval=8,
                checkpoint_interval=8,
                output_dir=tmpdir,
                seed=42,
            )
            trainer = Trainer(model, train_ds, t_cfg, val_dataset=val_ds)
            res = trainer.train()

            self.assertEqual(res.steps_completed, 16)
            self.assertLess(res.loss_history[-1], res.loss_history[0])
            self.assertEqual(len(res.val_loss_history), 2)
            self.assertIsNotNone(res.last_checkpoint)
            self.assertTrue(res.last_checkpoint.is_file())

            # Reload into a fresh model and confirm bit-identical logits
            reloaded = AutoLogR1(cfg)
            meta = load_checkpoint(res.last_checkpoint, model=reloaded, map_location="cpu")
            self.assertEqual(meta["step"], 16)

            probe = torch.tensor([[tok.bos_id, tok.eos_id, 5, 10]], dtype=torch.long)
            model.eval()
            reloaded.eval()
            with torch.no_grad():
                self.assertTrue(torch.allclose(model(probe), reloaded(probe), atol=1e-6))

            # Token generation shape & deterministic execution
            gen = generate_tokens(reloaded, probe, max_new_tokens=6, eos_id=tok.eos_id, temperature=0.0)
            self.assertGreaterEqual(gen.shape[1], probe.shape[1] + 1)
            self.assertLessEqual(gen.shape[1], probe.shape[1] + 6)

            # End-to-end hybrid diagnostic pipeline (with 6-gate Evidence Validator)
            pipe = HybridDiagnosticPipeline.from_profile(
                "android-automotive", model=reloaded, tokenizer=tok
            )
            analysis = pipe.analyze_lines(
                [
                    "[+0ms] I DCSM: Bluetooth discovery started",
                    "[+1000ms] I Bluetooth: Device discovered A4:5E:60:11:22:33",
                    "[+2000ms] I Bluetooth: Pairing initiated A4:5E:60:11:22:33",
                    "[+17000ms] E Bluetooth: Pairing timeout A4:5E:60:11:22:33",
                ],
                max_new_tokens=16,
            )
            # Even when a tiny under-trained model emits malformed JSON, the 6-gate validator
            # safely falls back to the verified deterministic diagnosis without crashing!
            self.assertEqual(analysis.report.use_case, "BLUETOOTH_DEVICE_PAIRING")
            self.assertEqual(analysis.report.status, "FAILED")
            self.assertEqual(analysis.report.error_code, "PAIRING_TIMEOUT")

    def test_optimizer_deduplicates_tied_weights_and_scheduler_bounds(self) -> None:
        cfg = AutoLogConfig(vocab_size=128, max_seq_len=32, n_layers=1, n_heads=2, hidden_size=32, intermediate_size=64)
        model = AutoLogR1(cfg)
        opt = build_adamw(model, learning_rate=1e-3, weight_decay=0.1)
        all_params = [p for g in opt.param_groups for p in g["params"]]
        self.assertEqual(len(all_params), len({id(p) for p in all_params}))

        sched = CosineWarmupScheduler(opt, max_steps=10, warmup_steps=2, peak_lr=1e-3, min_lr=1e-4)
        lrs = [sched.step() for _ in range(12)]
        self.assertAlmostEqual(lrs[0], 1e-3, places=6)
        self.assertAlmostEqual(lrs[-1], 1e-4, places=6)


if __name__ == "__main__":
    unittest.main()
