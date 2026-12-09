# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **Repository scaffold (v0.1 foundation):**
  - Added `pyproject.toml` and `.gitignore` for Python packaging and artifact/data hygiene.
  - Created package structure under `autolog/` (`model`, `data`, `diagnostics`, `training`, `instruction`, `inference`), `tokenizer/`, `evaluation/`, `tests/`, `packs/` (`android-core`, `android-phone`, `android-automotive`, `oem-adapters`), and `data/` workspaces.
  - Added YAML configurations for model tiers (`configs/model/autolog_50m.yaml`, `autolog_200m.yaml`, `autolog_1_5b.yaml`), local GPU smoke testing (`configs/training/smoke_test.yaml`), corpus mixture (`configs/data/corpus.yaml`), and diagnostic evaluation (`configs/evaluation/diagnostic_eval.yaml`).
  - Added scaffold smoke tests in `tests/test_scaffold.py`.
- **Platform-agnostic Android architecture & design documentation (`docs/`):**
  - `docs/README.md` — Documentation reading-order index.
  - `docs/system-architecture.md` — Hybrid deterministic + small-model architecture adaptable to any Android system (smartphones, tablets, Android Automotive OS / infotainment head units, CI benches).
  - `docs/data-and-tokenization.md` — Universal Logcat/dmesg parsing, session-consistent PII/secret redaction, 5-archetype dataset balance, JSONL/prompt schemas, leak-free splits, and 32K byte-level BPE tokenizer spec.
  - `docs/domain-packs.md` — Layered YAML Domain Pack spec (`android-core`, `android-phone`, `android-automotive`, `oem-adapter`) and starter cross-platform use-case state machines.
  - `docs/model-and-training.md` — Scratch-trained decoder-only Transformer spec (RoPE, SwiGLU, RMSNorm), scaling tiers, pretraining/SFT/verifiable-reward lifecycle, and quantization export.
  - `docs/evaluation-and-validation.md` — Six-gate runtime Evidence & Schema Validator, downgrade policies, confidence calibration, and stratified cross-platform / OOD evaluation suites.
- **Initial research blueprint:**
  - `AutoLog-R1_Research_and_System_Design.md` — Initial 1.5B automotive infotainment log-understanding research blueprint.

### Changed
- Updated root `README.md` with project overview, documentation index, repository layout, and test quick-start instructions.
