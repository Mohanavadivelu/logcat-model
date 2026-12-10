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
   Scaling tiers (`50M` starter → `200M` compact → `1.5B` ceiling), pretraining, SFT (`T001`–`T012`), verifiable-reward optimization, compute budgets, and quantization export.

5. **[AutoLog-R1 Small Language Model Specification](./small-language-model.md)**  
   Deep dive into the implemented scratch-trained PyTorch Transformer (`RMSNorm`, `RoPE`, causal SDPA + NaN-safe padding mask, `SwiGLU`, tied embeddings, exact `42,082,816`-parameter math, learning regimes, and observed GPU footprint).

6. **[Evaluation & Validation Strategy](./evaluation-and-validation.md)**  
   Six-gate runtime Evidence & Schema Validator, downgrade policies, confidence calibration, release-blocking metrics, and stratified cross-platform / OOD evaluation suites.

7. **[End-to-End Data Flow & Transformation Walkthrough](./data-flow-walkthrough.md)**  
   Concrete worked example tracing a real Android Logcat input stage-by-stage across every Python module—showing exact intermediate data shapes, token tensors, 6-gate validation, and final JSON output.

---

## Reference Material
- **[AutoLog-R1 Research & System Design](../AutoLog-R1_Research_and_System_Design.md)** — Original initial automotive research blueprint.
