"""Unit tests for Hugging Face / GGUF export and Ollama / LM Studio HTTP backends."""

import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from autolog.data import build_starter_corpus_samples, serialize_diagnostic_prompt
from autolog.inference import (
    HybridDiagnosticPipeline,
    OllamaBackend,
    OpenAICompatibleBackend,
)
from autolog.model import AutoLogConfig, AutoLogR1
from autolog.training import save_checkpoint
from deployment.export_hf import export_to_hf
from tokenizer import SPECIAL_TOKENS, train_bpe_tokenizer


class _FakeHTTPResponse:
    def __init__(self, payload: dict) -> None:
        self._bytes = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._bytes

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *args) -> None:
        return None


class TestHFExport(unittest.TestCase):
    def test_export_to_hf_safetensors_and_ollama_modelfile(self) -> None:
        samples = build_starter_corpus_samples()
        prompts = [serialize_diagnostic_prompt(s, include_target=True) for s in samples]
        tok = train_bpe_tokenizer(prompts * 4, vocab_size=512, min_frequency=2)

        cfg = AutoLogConfig(
            name="autolog-r1-tiny",
            vocab_size=tok.vocab_size,
            max_seq_len=128,
            n_layers=2,
            n_heads=4,
            hidden_size=64,
            intermediate_size=128,
            tie_embeddings=True,
        )
        model = AutoLogR1(cfg)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ckpt_path = save_checkpoint(tmp / "ckpt.pt", model=model, step=5)
            tok_path = tok.save(tmp / "tokenizer.json")
            out_dir = tmp / "hf_export"

            summary = export_to_hf(
                checkpoint_path=ckpt_path,
                output_dir=out_dir,
                tokenizer_path=tok_path,
                dtype="fp16",
                untie_on_export=False,
            )

            self.assertTrue((out_dir / "config.json").is_file())
            self.assertTrue((out_dir / "tokenizer.json").is_file())
            self.assertTrue((out_dir / "tokenizer_config.json").is_file())
            self.assertTrue((out_dir / "special_tokens_map.json").is_file())
            self.assertTrue((out_dir / "Modelfile.ollama").is_file())

            hf_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(hf_cfg["architectures"], ["LlamaForCausalLM"])
            self.assertEqual(hf_cfg["model_type"], "llama")
            self.assertEqual(hf_cfg["num_hidden_layers"], 2)
            self.assertEqual(hf_cfg["num_attention_heads"], 4)
            self.assertEqual(hf_cfg["num_key_value_heads"], 4)
            self.assertTrue(hf_cfg["tie_word_embeddings"])
            self.assertEqual(hf_cfg["eos_token_id"], tok.eos_id)

            tok_cfg = json.loads((out_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
            self.assertEqual(len(tok_cfg["added_tokens_decoder"]), len(SPECIAL_TOKENS))

            modelfile = (out_dir / "Modelfile.ollama").read_text(encoding="utf-8")
            self.assertIn("FROM ./autolog-r1-tiny-fp16.gguf", modelfile)
            self.assertIn('PARAMETER stop "<|json_end|>"', modelfile)

            # Verify exported tensor names & shapes
            weights_path = Path(summary["weights_file"])
            self.assertTrue(weights_path.is_file())
            if weights_path.suffix == ".safetensors":
                from safetensors.torch import load_file

                tensors = load_file(str(weights_path))
            else:
                tensors = torch.load(weights_path, map_location="cpu", weights_only=True)

            self.assertIn("model.embed_tokens.weight", tensors)
            self.assertIn("model.layers.0.self_attn.q_proj.weight", tensors)
            self.assertIn("model.layers.1.mlp.gate_proj.weight", tensors)
            self.assertIn("model.norm.weight", tensors)
            # Tied embeddings omit redundant lm_head.weight by default
            self.assertNotIn("lm_head.weight", tensors)
            self.assertEqual(tensors["model.embed_tokens.weight"].dtype, torch.float16)
            self.assertEqual(tuple(tensors["model.embed_tokens.weight"].shape), (tok.vocab_size, 64))

            # Explicit untie writes lm_head.weight
            out_untied = tmp / "hf_untied"
            export_to_hf(
                checkpoint_path=ckpt_path,
                output_dir=out_untied,
                tokenizer_path=tok_path,
                dtype="fp16",
                untie_on_export=True,
            )
            untied_cfg = json.loads((out_untied / "config.json").read_text(encoding="utf-8"))
            self.assertFalse(untied_cfg["tie_word_embeddings"])
            if (out_untied / "model.safetensors").is_file():
                from safetensors.torch import load_file

                untied_tensors = load_file(str(out_untied / "model.safetensors"))
                self.assertIn("lm_head.weight", untied_tensors)


class TestOllamaAndLMStudioBackends(unittest.TestCase):
    def setUp(self) -> None:
        self.lines = [
            "[+0ms] I DCSM: Bluetooth discovery started",
            "[+1000ms] I Bluetooth: Device discovered A4:5E:60:11:22:33",
            "[+2000ms] I Bluetooth: Pairing initiated A4:5E:60:11:22:33",
            "[+17000ms] E Bluetooth: Pairing timeout A4:5E:60:11:22:33",
        ]

    def test_ollama_backend_hybrid_happy_path(self) -> None:
        valid_json = json.dumps(
            {
                "use_case": "BLUETOOTH_DEVICE_PAIRING",
                "status": "FAILED",
                "failure_stage": "PAIRING",
                "error_code": "PAIRING_TIMEOUT",
                "evidence": [
                    {"line_id": 3, "supports": "BT_PAIRING_STARTED"},
                    {"line_id": 4, "supports": "BT_PAIRING_FAILED"},
                ],
                "explanation": "Pairing started for <MAC_1> and timed out after 15s.",
                "root_cause_hypothesis": "Remote device did not complete pairing.",
                "unknowns": ["Remote device logs are unavailable."],
            }
        )
        captured_requests = []

        def fake_urlopen(req, timeout=60.0):
            captured_requests.append((req.full_url, json.loads(req.data.decode("utf-8"))))
            return _FakeHTTPResponse({"response": valid_json})

        backend = OllamaBackend("autolog-r1-50m", base_url="http://localhost:11434")
        pipe = HybridDiagnosticPipeline.from_profile("android-automotive", backend=backend)

        with patch("autolog.inference.llm_backends.request.urlopen", side_effect=fake_urlopen):
            res = pipe.analyze_lines(self.lines, android_api=34, software_version="HU_5.2.1")

        self.assertEqual(len(captured_requests), 1)
        url, body = captured_requests[0]
        self.assertEqual(url, "http://localhost:11434/api/generate")
        self.assertTrue(body["raw"])
        self.assertEqual(body["model"], "autolog-r1-50m")
        self.assertEqual(res.report.validation.status, "PASSED")
        self.assertEqual(res.report.validation.authoritative_source, "hybrid")
        self.assertEqual(res.report.error_code, "PAIRING_TIMEOUT")

    def test_lmstudio_backend_contradiction_caught_by_validator(self) -> None:
        # Simulate LM Studio returning a contradictory SUCCESS verdict
        bad_json = json.dumps(
            {
                "use_case": "BLUETOOTH_DEVICE_PAIRING",
                "status": "SUCCESS",
                "evidence": [{"line_id": 3, "supports": "BT_PAIRING_STARTED"}],
                "explanation": "Incorrectly claimed pairing succeeded.",
                "unknowns": [],
            }
        )
        captured_requests = []

        def fake_urlopen(req, timeout=60.0):
            captured_requests.append((req.full_url, json.loads(req.data.decode("utf-8"))))
            return _FakeHTTPResponse({"choices": [{"text": bad_json}]})

        backend = OpenAICompatibleBackend(
            "autolog-r1-50m", base_url="http://localhost:1234/v1", api_key="lm-studio"
        )
        pipe = HybridDiagnosticPipeline.from_profile("android-automotive", backend=backend)

        with patch("autolog.inference.llm_backends.request.urlopen", side_effect=fake_urlopen):
            res = pipe.analyze_lines(self.lines)

        self.assertEqual(captured_requests[0][0], "http://localhost:1234/v1/completions")
        # Gate 5 catches the contradiction and restores authoritative FAILED verdict
        self.assertEqual(res.report.validation.status, "DOWNGRADED_TO_DETERMINISTIC")
        self.assertEqual(res.report.status, "FAILED")
        self.assertEqual(res.report.error_code, "PAIRING_TIMEOUT")


if __name__ == "__main__":
    unittest.main()
