# AutoLog-R1 (`logcat-model`)

Platform-agnostic Android log diagnostic engine and small scratch-trained language model for identifying **use cases**, **failures**, and **evidence-backed root-cause hypotheses** across any Android system (smartphones, tablets, Android Automotive OS / infotainment head units, and CI test benches).

## Documentation

Start with the design suite in [`docs/`](./docs/README.md):

1. [System Architecture](./docs/system-architecture.md)
2. [Data Pipeline & Tokenization](./docs/data-and-tokenization.md)
3. [Pluggable Domain Packs](./docs/domain-packs.md)
4. [Model Architecture & Training Strategy](./docs/model-and-training.md)
5. [Evaluation & Validation Strategy](./docs/evaluation-and-validation.md)

Original research blueprint: [AutoLog-R1_Research_and_System_Design.md](./AutoLog-R1_Research_and_System_Design.md)

## Repository Layout

```text
├── autolog/
│   ├── data/          # Logcat/dmesg parsing, PII redaction, windowing, packing
│   ├── diagnostics/   # Domain Pack loader, journey state engine, evidence validator
│   ├── model/         # Custom PyTorch decoder-only Transformer (RoPE, SwiGLU, RMSNorm)
│   ├── training/      # Pretraining loop, optimizer, scheduler, checkpointing
│   ├── instruction/   # SFT & verifiable-reward training
│   └── inference/     # Hybrid diagnostic pipeline & CLI/API
├── configs/           # Model tiers (50M, 200M, 1.5B), training, data, and eval configs
├── packs/             # Pluggable YAML Domain Packs (android-core, android-phone, android-automotive)
├── tokenizer/         # 32K Byte-Level BPE training & inspection scripts
├── evaluation/        # Stratified cross-platform & OOD benchmark runners
├── data/              # Local dataset workspaces (ignored by git except .gitkeep)
├── docs/              # Architecture & design specifications
└── tests/             # Unit & integration tests
```

## Quick Start

```powershell
# Run full unit test suite
python -m unittest discover -s tests -v

# Diagnose a saved Android log file (phone or infotainment)
python -m autolog.inference.cli --profile android-phone --file path/to/logcat.txt

# Capture & diagnose a live Android device / emulator activity launch via ADB
python -m autolog.inference.cli --profile android-phone --adb --launch-activity com.android.settings/.Settings

# Automatically collect a real, PII-sanitized JSONL dataset from any connected Android device/emulator
python -m autolog.data.adb_collector --profile android-phone --output-dir data/processed/pixel8_dataset --repeats 1

# Run stratified diagnostic benchmark (deterministic baseline)
python -m evaluation.benchmark

# Run local 50M GPU pretraining + checkpoint-reload smoke test
python -m autolog.training.pretrain --smoke-test --max-steps 6

# Export checkpoint to Hugging Face LlamaForCausalLM (for GGUF / Ollama / LM Studio)
python -m deployment.export_hf --checkpoint checkpoints/smoke_test/ckpt_step_6.pt --tokenizer checkpoints/smoke_test/tokenizer.json --output-dir exports/autolog-50m-hf

# Run hybrid CLI backed by a local Ollama or LM Studio GGUF server
python -m autolog.inference.cli --profile android-phone --adb --ollama-model autolog-r1-50m
```
