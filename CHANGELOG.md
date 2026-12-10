# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **Stage-by-stage project roadmap (`TODO.md`):**
  - Added `TODO.md` tracking completed foundation stages (Stages 0–4) and breaking all remaining work into structured Stages 5–14 with deliverables and exit criteria.
- **Hugging Face / GGUF export & Ollama / LM Studio serving support:**
  - Added `deployment/export_hf.py` (`autolog-export-hf`) exporting `AutoLogR1` `.pt` checkpoints directly into Hugging Face `LlamaForCausalLM` (`model.safetensors`, `config.json`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`) plus a ready-to-use `Modelfile.ollama` for `llama.cpp` GGUF conversion.
  - Added `OllamaBackend` and `OpenAICompatibleBackend` (LM Studio) in `autolog/inference/llm_backends.py` and wired them into `HybridDiagnosticPipeline` and `autolog/inference/cli.py` (`--ollama-model`, `--lmstudio-model`, `--api-base`) so locally served GGUFs stay protected by PII redaction, Domain Packs, and the six-gate Evidence Validator.
  - Added unit tests in `tests/test_deployment_and_backends.py` and documented Ollama/LM Studio usage in `docs/small-language-model.md` and `README.md`.
- **End-to-end data flow & small language model documentation:**
  - Added `docs/data-flow-walkthrough.md` tracing a concrete Android Logcat example through all eight implemented pipeline stages (input acquisition, parsing, session-consistent PII redaction, Domain Pack normalization, journey correlation, prompt serialization & BPE tokenization, `AutoLogR1` forward/decode pass, six-gate evidence validation, and final JSON/JSONL output).
  - Added `docs/small-language-model.md` detailing the implemented scratch-trained `AutoLogR1` PyTorch Transformer (internal blocks, exact `42,082,816`-parameter breakdown, scaling ladder, pretraining/SFT/verifiable-reward regimes, decoding, and observed local GPU benchmarks) and updated `docs/README.md`.
- **Automated ADB dataset collector & Android API 37 Domain Pack tuning:**
  - Added automated cross-device ADB dataset collector (`autolog/data/adb_collector.py`, script `autolog-collect-adb`) with dynamic launcher-activity discovery (`discover_launchable_activities`), 5-archetype live scenario execution (`SUCCESS`, `FAILED`, `IN_PROGRESS`, `UNKNOWN`, confounders), evidence-preserving context pruning (`select_diagnostic_window_lines`), PII zero-leak verification, deduplication, and leak-free `session_id` `train`/`val`/`test` JSONL splits.
  - Tuned `packs/android-core/` and `packs/android-phone/` for real Android API 37 log patterns: invalid-activity start rejection (`APP_START_REJECTED` / `result code=-92`), standalone foreground runtime crashes (`APP_RUNTIME_SESSION` with cold-start guard), and live `WifiService` + `ConnectivityService` Wi-Fi reconnection signatures.
  - Added unit tests in `tests/test_adb_collector.py`.
- **SFT trainer, verifiable rewards, stratified evaluation & live ADB CLI (v0.2):**
  - Added SFT dataset & dynamic-padding collator (`autolog/instruction/sft_dataset.py`) and BF16/grad-accumulation SFT trainer (`autolog/instruction/sft_train.py`) with prompt-loss masking (`-100`).
  - Added programmatic verifiable reward scorer (`autolog/instruction/reward_functions.py`) implementing the composite diagnostic reward and hallucination penalty (ready for GRPO-style reasoning optimization).
  - Added stratified cross-platform evaluation benchmark (`evaluation/benchmark.py`) reporting per-slice accuracy, failure recall, false-positive rate, evidence P/R, abstention accuracy, and hallucinated `line_id` rate.
  - Added developer/CI CLI (`autolog/inference/cli.py`, script `autolog-diagnose`) supporting offline log files and live `adb` capture (with auto-SDK discovery and activity cold-start capture).
  - Added unit tests in `tests/test_instruction_and_eval.py`.
- **50M PyTorch `AutoLogR1` model, training loop, checkpointing & hybrid inference (Step 4):**
  - Implemented custom scratch-trained decoder-only Transformer under `autolog/model/` (`config.py`, `embeddings.py` with `RMSNorm` + `RotaryEmbedding`, `attention.py` with causal SDPA + padding mask safety, `transformer_block.py` with `SwiGLU`, `initialization.py`, and `model.py` with tied embeddings and gradient checkpointing).
  - Implemented training stack under `autolog/training/` (`optimizer.py` AdamW with decay-group separation, `scheduler.py` cosine warmup, `checkpoint.py` resumable save/load with RNG states, `trainer.py` BF16/gradient-accumulation trainer, and `pretrain.py` v0.1 smoke-test CLI).
  - Implemented autoregressive generation (`autolog/inference/generate.py`) and end-to-end `HybridDiagnosticPipeline` (`autolog/inference/diagnostic_pipeline.py`) linking parsing, PII redaction, Domain Packs, Journey Engine, model generation, and the six-gate Evidence Validator.
  - Added model, causal-masking, checkpoint-recovery, and end-to-end hybrid pipeline tests in `tests/test_model.py`.
  - Validated the diagnostic pipeline against live Android API 37 Pixel 8 emulator Logcat (`com.android.settings` cold start).
- **32K Byte-Level BPE tokenizer, JSONL dataset builder & sequence packer (Step 3):**
  - Added Byte-Level BPE tokenizer wrapper (`tokenizer/tokenizer_utils.py`), training CLI/API (`tokenizer/train_tokenizer.py`), and token-efficiency inspector (`tokenizer/inspect_tokenizer.py`) preserving all 15 reserved special tokens.
  - Added exact deduplication and leak-free session/group-aware splitting (`autolog/data/deduplication.py`).
  - Added canonical v1.0 JSONL `DiagnosticSample` schema, cross-platform prompt serializer (`raw`/`normalized`/`mixed`), SFT prompt-loss masking (`-100` prior to `<|diagnosis|>`), and starter phone + automotive fixture generator (`autolog/data/dataset_builder.py`).
  - Added fixed-length causal LM sequence packer, NumPy shard I/O, and `PackedCausalDataset` (`autolog/data/sequence_packer.py`).
  - Added unit tests in `tests/test_tokenizer.py`.
- **Data pipeline, Domain Packs & deterministic diagnostics (Step 2):**
  - Added universal Android log parser (`autolog/data/log_parser.py`) supporting `threadtime`, `brief`, `time`, `dmesg`, buffer headers, monotonic clock-jump handling, burst folding, and time-window segmentation.
  - Added session-consistent PII and secret redactor (`autolog/data/sanitizer.py`) with cross-platform pseudonymization (`<MAC_n>`, `<BSSID_n>`, `<SSID_n>`, `<BT_NAME_n>`, `<PHONE_n>`, `<DEVICE_ID_n>`, `<VIN_n>`, `<IP_n>`, `<EMAIL_n>`, `<GPS_n>`, `<SECRET>`) and automated leak scanner (`scan_for_pii`).
  - Added layered YAML Domain Pack loader (`autolog/diagnostics/pack_loader.py`) and starter packs under `packs/android-core/`, `packs/android-phone/`, and `packs/android-automotive/` covering `APP_COLD_START`, `WIFI_NETWORK_CONNECT`, `BLUETOOTH_DEVICE_PAIRING`, and `BT_PROFILE_CONNECT`.
  - Added canonical diagnostic schemas (`autolog/diagnostics/event_schema.py`), `EventNormalizer` (`event_normalizer.py`), `JourneyEngine` (`usecase_engine.py`) with concurrent entity correlation, confounder guards, and explicit timeout gating.
  - Added six-gate runtime `EvidenceValidator` (`autolog/diagnostics/evidence_validator.py`) enforcing JSON/schema/taxonomy validity, exact `line_id` existence, evidence grounding, authoritative state consistency, and confidence/overclaim guards.
  - Added unit test suites in `tests/test_data_pipeline.py` and `tests/test_diagnostics.py`.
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
