# Documentation Index

Architecture and implementation blueprints for the platform-agnostic Android log diagnostic system (adaptable across Android smartphones, tablets, Android Automotive OS / infotainment head units, and embedded Android devices).

## Reading Order

1. **[System Architecture](./system-architecture.md)**  
   End-to-end hybrid architecture combining deterministic Android log/state processing with a small diagnostic language model, deployment topologies, and core guardrails.

2. **[Data Pipeline & Tokenization](./data-and-tokenization.md)**  
   Logcat/bugreport/dmesg parsing, session-consistent PII & secret redaction, 5-archetype dataset balance, canonical JSONL/prompt schemas, leak-free splitting, and 32K byte-level BPE tokenizer design.

3. **[Pluggable Domain Packs](./domain-packs.md)**  
   Composable YAML pack architecture (`android-core` + `android-phone` / `android-automotive` + `oem-adapter`), event extraction rules, use-case state machines, negative guards, and v0.1 starter scope.

4. **[Model Architecture & Training Strategy](./model-and-training.md)**  
   Custom PyTorch decoder-only Transformer (RoPE, SwiGLU, RMSNorm), staged scaling tiers (`50M` starter → `200M` compact → `1.5B` ceiling), pretraining, SFT (`T001`–`T012`), verifiable-reward optimization, and quantization export.

5. **[Evaluation & Validation Strategy](./evaluation-and-validation.md)**  
   Six-gate runtime Evidence & Schema Validator, downgrade policies, confidence calibration, release-blocking metrics, and stratified cross-platform / OOD evaluation suites.

---

## Reference Material
- **[AutoLog-R1 Research & System Design](../AutoLog-R1_Research_and_System_Design.md)** — Original initial automotive research blueprint.
