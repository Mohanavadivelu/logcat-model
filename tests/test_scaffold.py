"""Smoke tests verifying repository scaffold, package imports, and YAML configs."""

from pathlib import Path
import unittest
import yaml

import autolog
import autolog.data
import autolog.diagnostics
import autolog.inference
import autolog.instruction
import autolog.model
import autolog.training


REPO_ROOT = Path(__file__).resolve().parent.parent


class TestScaffold(unittest.TestCase):
    def test_package_version(self) -> None:
        self.assertEqual(autolog.__version__, "0.1.0")

    def test_model_configs_load(self) -> None:
        expected_models = {
            "configs/model/autolog_50m.yaml": ("autolog-r1-50m", 8, 512),
            "configs/model/autolog_200m.yaml": ("autolog-r1-200m", 16, 896),
            "configs/model/autolog_1_5b.yaml": ("autolog-r1-1.5b", 28, 2048),
        }
        for rel_path, (name, n_layers, hidden_size) in expected_models.items():
            cfg_path = REPO_ROOT / rel_path
            self.assertTrue(cfg_path.is_file(), f"Missing {rel_path}")
            data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            model_cfg = data["model"]
            self.assertEqual(model_cfg["name"], name)
            self.assertEqual(model_cfg["n_layers"], n_layers)
            self.assertEqual(model_cfg["hidden_size"], hidden_size)
            self.assertEqual(model_cfg["vocab_size"], 32000)

    def test_pipeline_configs_load(self) -> None:
        for rel_path in (
            "configs/training/smoke_test.yaml",
            "configs/data/corpus.yaml",
            "configs/evaluation/diagnostic_eval.yaml",
        ):
            cfg_path = REPO_ROOT / rel_path
            self.assertTrue(cfg_path.is_file(), f"Missing {rel_path}")
            data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            self.assertIsInstance(data, dict)
            self.assertTrue(len(data) > 0)


if __name__ == "__main__":
    unittest.main()
