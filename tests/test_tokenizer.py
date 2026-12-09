"""Unit tests for Byte-Level BPE tokenizer training, inspection, SFT masking, and packing."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from autolog.data import (
    IGNORE_INDEX,
    PackedCausalDataset,
    build_starter_corpus_samples,
    deduplicate_samples,
    group_aware_split,
    load_jsonl_samples,
    load_packed_shard,
    pack_token_sequences,
    save_jsonl_samples,
    save_packed_shard,
    serialize_diagnostic_prompt,
    tokenize_sft_sample,
)
from tokenizer import (
    SPECIAL_TOKENS,
    AutoLogTokenizer,
    evaluate_tokenizer,
    train_bpe_tokenizer,
)


class TestTokenizerAndPacking(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.samples = build_starter_corpus_samples()
        cls.prompts = [serialize_diagnostic_prompt(s, include_target=True) for s in cls.samples]
        cls.tokenizer = train_bpe_tokenizer(
            cls.prompts * 4,
            vocab_size=600,
            min_frequency=2,
        )

    def test_special_token_integrity_and_round_trip(self) -> None:
        metrics = evaluate_tokenizer(
            self.tokenizer,
            log_lines=[
                "03-14 10:15:02.104 1245 1302 E AndroidRuntime: FATAL EXCEPTION: main (0xdeadbeef)",
                "Unicode app name: 音楽プレイヤー / café / 🚀",
            ],
            diagnostic_prompts=self.prompts,
        )
        self.assertTrue(metrics["special_token_integrity"])
        self.assertEqual(metrics["broken_special_tokens"], [])
        self.assertEqual(metrics["round_trip_exact_rate"], 1.0)
        self.assertGreater(metrics["avg_tokens_per_log_line"], 0.0)
        self.assertGreater(metrics["avg_tokens_per_prompt"], 0.0)

        for tok in SPECIAL_TOKENS:
            self.assertEqual(len(self.tokenizer.encode(tok)), 1)

    def test_save_and_reload_tokenizer(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tok_path = Path(tmpdir) / "tokenizer.json"
            self.tokenizer.save(tok_path)
            reloaded = AutoLogTokenizer.load(tok_path)
            self.assertEqual(reloaded.vocab_size, self.tokenizer.vocab_size)
            self.assertEqual(reloaded.encode(self.prompts[0]), self.tokenizer.encode(self.prompts[0]))

    def test_sft_prompt_loss_masking_and_input_modes(self) -> None:
        # Mixed mode sample
        sample = self.samples[0]
        input_ids, labels = tokenize_sft_sample(sample, self.tokenizer)
        self.assertEqual(len(input_ids), len(labels))

        diag_pos = input_ids.index(self.tokenizer.diagnosis_id)
        # Everything strictly before diag_pos in labels is masked (-100)
        self.assertTrue(all(lbl == IGNORE_INDEX for lbl in labels[:diag_pos]))
        # At diag_pos, label predicts the token right after <|diagnosis|>, i.e. <|json_start|>
        self.assertEqual(labels[diag_pos], self.tokenizer.json_start_id)
        self.assertNotIn(IGNORE_INDEX, labels[diag_pos:])
        self.assertEqual(labels[-1], self.tokenizer.eos_id)

        # Inference mode omits target JSON
        infer_prompt = serialize_diagnostic_prompt(sample, include_target=False)
        self.assertTrue(infer_prompt.endswith("<|assistant|><|diagnosis|><|json_start|>"))
        self.assertNotIn("<|json_end|>", infer_prompt)

        # Raw-only sample omits <|event|> lines
        raw_prompt = serialize_diagnostic_prompt(self.samples[2], include_target=True)
        self.assertIn("<|log|>", raw_prompt)
        self.assertNotIn("<|event|>", raw_prompt)

    def test_jsonl_roundtrip_dedup_and_leak_free_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            jsonl_path = Path(tmpdir) / "starter.jsonl"
            save_jsonl_samples(self.samples, jsonl_path)
            loaded = load_jsonl_samples(jsonl_path)
            self.assertEqual(len(loaded), len(self.samples))
            self.assertEqual(loaded[0].sample_id, self.samples[0].sample_id)

        # Deduplication removes exact duplicate while keeping unique samples
        raw_dicts = [s.to_dict() for s in self.samples]
        dup_list = raw_dicts + [dict(raw_dicts[0])]
        unique, removed = deduplicate_samples(dup_list)
        self.assertEqual(removed, 1)
        self.assertEqual(len(unique), len(self.samples))

        # Group-aware split: add multiple windows per session and assert zero overlap
        multi_session = []
        for sess_idx in range(6):
            for win_idx in range(2):
                item = dict(raw_dicts[sess_idx % len(raw_dicts)])
                item["sample_id"] = f"S{sess_idx}_W{win_idx}"
                item["provenance"] = {"session_id": f"session_{sess_idx}"}
                multi_session.append(item)

        splits = group_aware_split(multi_session, group_key="session_id", train_ratio=0.6, val_ratio=0.2, seed=7)
        train_sessions = {s["provenance"]["session_id"] for s in splits["train"]}
        val_sessions = {s["provenance"]["session_id"] for s in splits["val"]}
        test_sessions = {s["provenance"]["session_id"] for s in splits["test"]}

        self.assertTrue(train_sessions)
        self.assertTrue(val_sessions)
        self.assertTrue(test_sessions)
        self.assertEqual(train_sessions & val_sessions, set())
        self.assertEqual(train_sessions & test_sessions, set())
        self.assertEqual(val_sessions & test_sessions, set())

    def test_sequence_packing_alignment_and_shard_io(self) -> None:
        encoded = [self.tokenizer.encode(p) for p in self.prompts * 3]
        seq_len = 64
        blocks = pack_token_sequences(
            encoded,
            seq_len=seq_len,
            eos_id=self.tokenizer.eos_id,
            drop_remainder=True,
        )
        self.assertEqual(blocks.ndim, 2)
        self.assertEqual(blocks.shape[1], seq_len + 1)
        self.assertGreater(blocks.shape[0], 0)

        with tempfile.TemporaryDirectory() as tmpdir:
            shard_path = save_packed_shard(blocks, Path(tmpdir) / "train_000.npy")
            reloaded = load_packed_shard(shard_path)
            np.testing.assert_array_equal(blocks, reloaded)

            ds = PackedCausalDataset.from_shard(shard_path, as_torch=False)
            self.assertEqual(len(ds), blocks.shape[0])
            inp, tgt = ds[0]
            self.assertEqual(inp.shape, (seq_len,))
            self.assertEqual(tgt.shape, (seq_len,))
            np.testing.assert_array_equal(inp[1:], tgt[:-1])


if __name__ == "__main__":
    unittest.main()
