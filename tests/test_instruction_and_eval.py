"""Unit tests for SFT dataset/trainer, verifiable reward scoring, and stratified benchmark."""

import json
from pathlib import Path
import tempfile
import unittest

import torch

from autolog.data import IGNORE_INDEX, build_starter_corpus_samples, serialize_diagnostic_prompt
from autolog.diagnostics import load_domain_pack
from autolog.instruction import (
    SFTConfig,
    SFTDiagnosticDataset,
    SFTTrainer,
    collate_sft_batch,
    compute_verifiable_reward,
)
from autolog.model import AutoLogConfig, AutoLogR1
from evaluation.benchmark import run_benchmark
from tokenizer import train_bpe_tokenizer


class TestVerifiableReward(unittest.TestCase):
    def setUp(self) -> None:
        self.pack = load_domain_pack("android-automotive")
        self.expected = {
            "use_case": "BLUETOOTH_DEVICE_PAIRING",
            "status": "FAILED",
            "failure_stage": "PAIRING",
            "error_code": "PAIRING_TIMEOUT",
            "evidence": [
                {"line_id": 103, "supports": "BT_PAIRING_STARTED"},
                {"line_id": 104, "supports": "BT_PAIRING_FAILED"},
            ],
            "explanation": "Pairing timed out.",
            "unknowns": ["Remote logs unavailable."],
        }

    def test_perfect_prediction_scores_one(self) -> None:
        raw = f"<|json_start|>{json.dumps(self.expected)}<|json_end|>"
        r = compute_verifiable_reward(
            raw, self.expected, valid_line_ids=[101, 102, 103, 104], pack=self.pack
        )
        self.assertTrue(r.json_valid)
        self.assertEqual(r.hallucination_penalty, 0.0)
        self.assertAlmostEqual(r.total_reward, 1.0, places=4)

    def test_hallucinated_line_id_penalized(self) -> None:
        bad = dict(self.expected)
        bad["evidence"] = [{"line_id": 999, "supports": "BT_PAIRING_FAILED"}]
        r = compute_verifiable_reward(
            json.dumps(bad), self.expected, valid_line_ids=[101, 102, 103, 104], pack=self.pack
        )
        self.assertEqual(r.hallucinated_line_ids, (999,))
        self.assertGreater(r.hallucination_penalty, 0.0)
        self.assertLess(r.total_reward, 0.5)

    def test_invalid_json_scores_zero(self) -> None:
        r = compute_verifiable_reward(
            "not json at all", self.expected, valid_line_ids=[101, 102, 103, 104]
        )
        self.assertFalse(r.json_valid)
        self.assertEqual(r.total_reward, 0.0)


class TestSFTAndBenchmark(unittest.TestCase):
    def test_sft_dataset_collation_and_decreasing_loss(self) -> None:
        samples = build_starter_corpus_samples()
        prompts = [serialize_diagnostic_prompt(s, include_target=True) for s in samples]
        tok = train_bpe_tokenizer(prompts * 6, vocab_size=512, min_frequency=2)

        ds = SFTDiagnosticDataset(samples, tok, max_seq_len=256)
        self.assertEqual(len(ds), len(samples))

        inp, lbl, mask = collate_sft_batch([ds[0], ds[1]], pad_id=tok.pad_id)
        self.assertEqual(inp.shape, lbl.shape)
        self.assertEqual(inp.shape, mask.shape)
        # Shorter sequence must have mask == 0 and lbl == IGNORE_INDEX in padded tail
        len0, len1 = len(ds[0][0]), len(ds[1][0])
        if len0 != len1:
            shorter_row = 0 if len0 < len1 else 1
            shorter_len = min(len0, len1)
            self.assertTrue(bool((mask[shorter_row, shorter_len:] == 0).all()))
            self.assertTrue(bool((lbl[shorter_row, shorter_len:] == IGNORE_INDEX).all()))

        cfg = AutoLogConfig(
            name="tiny-sft",
            vocab_size=tok.vocab_size,
            max_seq_len=256,
            n_layers=2,
            n_heads=4,
            hidden_size=64,
            intermediate_size=128,
            tie_embeddings=True,
        )
        model = AutoLogR1(cfg)

        with tempfile.TemporaryDirectory() as tmpdir:
            sft_cfg = SFTConfig(
                max_steps=16,
                micro_batch_size=2,
                gradient_accumulation_steps=1,
                learning_rate=3e-3,
                min_learning_rate=3e-4,
                dtype="fp32",
                device="cpu",
                eval_interval=8,
                checkpoint_interval=16,
                output_dir=tmpdir,
                seed=7,
            )
            trainer = SFTTrainer(model, ds, sft_cfg, val_dataset=ds)
            res = trainer.train()
            self.assertEqual(res.steps_completed, 16)
            self.assertLess(res.loss_history[-1], res.loss_history[0])
            self.assertTrue(res.last_checkpoint is not None and res.last_checkpoint.is_file())

    def test_stratified_benchmark_deterministic_baseline(self) -> None:
        samples = build_starter_corpus_samples()
        scorecard = run_benchmark(samples, checkpoint_label="deterministic-baseline")
        overall = scorecard["overall"]
        self.assertEqual(overall["count"], len(samples))
        self.assertEqual(overall["use_case_accuracy"], 1.0)
        self.assertEqual(overall["status_accuracy"], 1.0)
        self.assertEqual(overall["failure_detection_recall"], 1.0)
        self.assertEqual(overall["false_positive_rate"], 0.0)
        self.assertEqual(overall["hallucinated_line_id_rate"], 0.0)
        self.assertEqual(overall["abstention_accuracy"], 1.0)
        self.assertIn("android_phone", scorecard["slices"])
        self.assertIn("android_automotive", scorecard["slices"])
        self.assertIn("negative_confounders", scorecard["slices"])


if __name__ == "__main__":
    unittest.main()
