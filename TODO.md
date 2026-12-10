# AutoLog-R1 Project To-Do & Stage Roadmap

Living stage-by-stage checklist tracking completed milestones and all remaining pending stages.

---

## Completed Foundation

- [x] **Stage 0 — Architecture & Design Documentation (`docs/`):** System architecture, data & tokenization, Domain Packs, model & training, evaluation & validation, end-to-end data-flow walkthrough, and small language model specification.
- [x] **Stage 1 — Repository Scaffold & Base Configs:** `pyproject.toml`, `.gitignore`, `autolog/` package layout, `50M` / `200M` / `1.5B` model configs, smoke-test & eval configs.
- [x] **Stage 2 — Universal Data Pipeline & Deterministic Diagnostics:** Logcat/`dmesg` parser, session-consistent PII redactor + leak scanner, layered YAML Domain Packs (`android-core`, `android-phone`, `android-automotive`), `EventNormalizer`, `JourneyEngine`, and Six-Gate `EvidenceValidator`.
- [x] **Stage 3 — Byte-Level BPE Tokenizer & Packing:** 15-special-token BPE trainer/inspector, exact deduplication, leak-free `session_id` splitter, SFT prompt-loss masking, and packed causal shards.
- [x] **Stage 4 — `AutoLogR1` Model, Trainers, CLI, ADB Collector & Ollama/LM Studio Support:** Custom PyTorch Transformer (`42.08M` verified params), BF16 pretrainer, SFT trainer, verifiable reward scorer, stratified benchmark, live `adb` CLI, automated cross-device ADB dataset collector (verified live on Pixel 8 API 37), HF `LlamaForCausalLM` exporter, and Ollama/LM Studio HTTP backends (**43/43 tests passing**).

---

## Pending Stages

### Stage 5 — Corpus Ingestion & Provenance Manifest
**Target module:** `autolog/data/ingestion.py`
- [ ] Build unified ingestion loaders for open-source Android/AOSP documentation, Linux kernel docs, Java/Kotlin/C++ source files, and offline `.log` / `bugreport` dumps under `data/raw/`.
- [ ] Enforce mandatory license, source, platform, and collection provenance tracking (`corpus_manifest.json`).
- [ ] Run automated `SessionSanitizer` + `scan_for_pii()` gates and exact/near-duplicate filtering before promoting data to `data/processed/`.
- [ ] Add unit tests verifying provenance validation and zero-leak ingestion.
- **Exit criterion:** Reproducible, license-audited pretraining + log corpus ready for production 32K tokenizer training.

### Stage 6 — Scale Up Real SFT & Held-Out OOD Datasets
**Target modules:** `autolog/data/adb_collector.py`, `data/processed/`, `data/evaluation/`
- [ ] Expand `adb_collector.py` scenarios to cover Bluetooth, USB, Camera, Permissions, AudioFocus, ANRs, and Android Automotive OS (AAOS) emulator runs.
- [ ] Collect multi-repeat live traces across devices/emulators and ingest offline phone/HU captures (if available) into balanced 5-archetype JSONL datasets (`SUCCESS`, `FAILED`, `IN_PROGRESS`, `UNKNOWN`, negative/confounders).
- [ ] Build a permanent, leak-free held-out **OOD evaluation split** containing unseen Android API versions, unseen OEM tags, and `raw`-only traces.
- **Exit criterion:** Multi-hundred-sample leak-free `train`/`val`/`test`/`ood` JSONL splits with zero `session_id` overlap and 0 PII leaks.

### Stage 7 — Expand Domain Packs & Pack CI Validation
**Target modules:** `packs/`, `tests/test_diagnostics.py`
- [ ] Expand `packs/android-automotive/` with USB enumeration, Android Auto projection, CarPlay projection, Audio routing, and Telephony use cases.
- [ ] Expand `packs/android-phone/` with Bluetooth audio/wearables, Camera open/session, Cellular/Modem, Permissions, and Battery/Power use cases.
- [ ] Add per-pack `fixtures/` suites covering all 5 archetypes for every use case.
- [ ] Add automated pack JSON Schema + linear-time regex validation tests in CI.
- **Exit criterion:** All phone and automotive Domain Packs pass automated schema and 5-archetype fixture tests.

### Stage 8 — Production 32K Tokenizer & First Real `50M` Training Run
**Target modules:** `tokenizer/`, `autolog/training/pretrain.py`, `autolog/instruction/sft_train.py`, `evaluation/benchmark.py`
- [ ] Train the production **32,000-token** Byte-Level BPE tokenizer on the Stage 5 + Stage 6 corpus and verify held-out compression & identifier fragmentation via `tokenizer/inspect_tokenizer.py`.
- [ ] Run a real `autolog-r1-50m` **Base → Domain → Instruct (SFT)** training pipeline (beyond the 6-step smoke test) with tracked validation loss & perplexity.
- [ ] Benchmark the trained `50M` hybrid checkpoint against the deterministic baseline in `evaluation/benchmark.py`, specifically measuring lift on `ood_raw_only` traces.
- **Exit criterion:** Trained `50M` SFT checkpoint produces schema-valid, evidence-grounded JSON on held-out phone and automotive traces with 0% hallucinated `line_id`s after validation.

### Stage 9 — Distributed Multi-GPU Training
**Target module:** `autolog/training/distributed.py`
- [ ] Add PyTorch `DDP` and `FSDP` wrappers with synchronized checkpointing, distributed samplers, and gradient-norm logging.
- [ ] Measure multi-GPU throughput (`tokens/sec`) and scaling efficiency to size `autolog-r1-200m` and `autolog-r1-1.5b` training runs accurately.
- [ ] Add single-process/mock distributed unit tests.
- **Exit criterion:** Verified resumable multi-GPU training path ready for `200M` / `1.5B` scale-up.

### Stage 10 — Verifiable-Reward / GRPO Reasoning Optimization
**Target modules:** `autolog/instruction/reward_functions.py`, `autolog/instruction/grpo_train.py`
- [ ] Wire `compute_verifiable_reward()` (`R_u`, `R_s`, `R_f`, `R_e`, `R_j`, `R_a`, and hallucination penalties) into a GRPO-style verifiable-reward optimization loop starting from the Stage 8 SFT checkpoint.
- [ ] Run ablations on reward weights and KL regularization against the held-out SFT and OOD evaluation slices.
- **Exit criterion:** Measurable improvement over SFT on held-out failure detection recall, evidence F1, and `UNKNOWN` abstention accuracy without increasing false positives.

### Stage 11 — Post-Hoc Confidence Calibration
**Target module:** `autolog/diagnostics/confidence_calibration.py`
- [ ] Extract token-level verdict log-probabilities + deterministic agreement features from held-out validation predictions.
- [ ] Implement post-hoc temperature scaling and/or isotonic regression calibrator.
- [ ] Evaluate calibration quality using Expected Calibration Error (**ECE**) and **Brier score** on both in-distribution and OOD splits before enabling non-`null` confidence output in `EvidenceValidator`.
- **Exit criterion:** Calibrated confidence scores pass ECE/Brier thresholds on held-out validation splits.

### Stage 12 — Automated GGUF Quantization & Regression Check
**Target modules:** `deployment/quantize.py`, `evaluation/benchmark.py`
- [ ] Automate `llama.cpp` `convert_hf_to_gguf.py` + `llama-quantize` (`FP16`, `Q8_0`, `Q4_K_M`) on top of `deployment/export_hf.py`.
- [ ] Run automated quantization regression benchmarks comparing BF16/FP16 vs. `Q8_0` / `Q4_K_M` via `OllamaBackend` / `OpenAICompatibleBackend` across all 5 evaluation slices.
- [ ] Verify end-to-end live `autolog-diagnose --adb --ollama-model` triage on a connected Android device/emulator.
- **Exit criterion:** Quantized GGUF artifact runs in Ollama & LM Studio within strict accuracy/FPR tolerance of the full-precision checkpoint.

### Stage 13 — Backend Diagnostic REST API
**Target module:** `autolog/inference/api.py`
- [ ] Implement HTTP REST service exposing:
  - `POST /api/v1/analyze`
  - `POST /api/v1/events/batch`
  - `POST /api/v1/journeys`
  - `POST /api/v1/diagnostics`
  - `POST /api/v1/diagnostics/feedback`
- [ ] Enforce request/response schema validation, idempotency, deduplication, and authentication hooks.
- [ ] Add API integration tests.
- **Exit criterion:** Stateless and fleet diagnostic endpoints pass automated integration tests.

### Stage 14 — On-Device Offline Queue & Engineer Feedback Loop
**Target modules:** `deployment/hu_agent/`, `autolog/data/`
- [ ] Implement durable local SQLite offline queue with bounded storage, retention policy, and retryable batched upload for Android devices / infotainment HUs.
- [ ] Build the engineer review/correction ingestion workflow turning verified `/api/v1/diagnostics/feedback` records into sanitized, deduplicated JSONL samples for future SFT cycles.
- **Exit criterion:** End-to-end closed loop from device capture → offline queue → backend diagnosis → engineer correction → curated retraining dataset.
