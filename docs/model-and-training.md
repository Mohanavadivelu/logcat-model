# Model Architecture & Training Strategy

**Status:** Draft v0.1  
**Parent document:** [system-architecture.md](./system-architecture.md)  
**Related:** [data-and-tokenization.md](./data-and-tokenization.md), [evaluation-and-validation.md](./evaluation-and-validation.md)  
**Scope:** Scratch-trained small decoder-only Transformer architecture, scaling tiers (50M starter → compact production → 1.5B ceiling), pretraining, diagnostic SFT, verifiable-reward optimization, and hardware/compute strategy.

---

## 1. Design Philosophy: Small, Specialized, Scratch-Trained

The objective is not to train a general-purpose chatbot. It is to build a **compact, fast, auditable Android log-understanding model** trained from random initialization that excels at:

- Parsing raw and normalized Android logs across phones, tablets, and infotainment head units (AAOS).
- Identifying the active user/system use case and journey progression.
- Detecting real failures, localizing failure stages, citing exact `line_id` evidence, and abstaining (`UNKNOWN`) when logs are inconclusive.

**Scale-on-evidence rule:** Start with a **~50M parameter** model locally to prove the entire tokenizer, data loader, training loop, checkpointing, and diagnostic validation stack. Only scale to intermediate (**150M–300M**) or larger (**~1.5B**) tiers after smaller runs prove stable training and clean data quality.

---

## 2. Model Architecture

All model tiers share the same clean, custom PyTorch **decoder-only Transformer** implementation:

| Building Block | Choice | Rationale |
| --- | --- | --- |
| Backbone | Decoder-only Transformer | Unified causal modeling for raw log continuation and structured JSON diagnosis |
| Attention | Multi-head causal self-attention (`SDPA` / FlashAttention) | Exact causal masking, hardware-accelerated kernels on Ampere+ GPUs |
| Position Encoding | Rotary Positional Embeddings (**RoPE**) | Strong relative-distance modeling for log sequences; supports context extension (1K → 4K → 8K) |
| Feed-Forward | **SwiGLU** | Improved parameter efficiency per FLOP over standard GELU MLP |
| Normalization | Pre-norm **RMSNorm** | Simple, fast, numerically stable during BF16 training |
| Tokenizer / Vocab | Byte-level BPE, **32,000** tokens | Zero `<\|unk\|>` on arbitrary stack traces, hex dumps, and OEM tags |
| Weight Tying | Tied input/output embeddings (default at ≤300M; evaluate at 1.5B) | Saves ~16M–65M parameters on compact models |

### 2.1 Model Scaling Tiers

| Parameter | `autolog-50m` *(v0.1 Starter)* | `autolog-200m` *(Compact Edge/CLI)* | `autolog-1.5b` *(Full Target)* |
| --- | --- | --- | --- |
| Layers (`n_layers`) | 8 | 16 | 28 |
| Hidden size (`d_model`) | 512 | 896 | 2,048 |
| Attention heads (`n_heads`) | 8 | 14 | 16 |
| Head dim (`d_head`) | 64 | 64 | 128 |
| SwiGLU intermediate (`d_ff`) | 1,408 | 2,432 | 5,504 |
| Vocabulary (`vocab_size`) | 32,000 | 32,000 | 32,000 |
| Context length (`max_seq_len`) | 1,024 *(smoke)* / 2,048 | 4,096 | 4,096 → 8,192 |
| Tied embeddings | `true` | `true` | Evaluate (`true`/`false`) |
| Precision | BF16 | BF16 | BF16 |
| Target hardware | Local RTX A2000 12GB | Single 24GB+ GPU / Multi-GPU | Multi-GPU / Cloud (FSDP) |

*Note: Exact parameter counts must be verified by an automated unit test (`tests/test_model.py`) before locking any config.*

### 2.2 Core Module Contract (`autolog/model/`)

```python
# Core PyTorch modules
RMSNorm
RotaryEmbedding
CausalSelfAttention
SwiGLU
TransformerBlock
AutoLogR1
```

Forward interface:
- `input_ids`: `[batch_size, seq_len]`
- `attention_mask` *(optional)*: padding / document-boundary mask
- `logits`: `[batch_size, seq_len, vocab_size]`

Initialization:
- Linear and embedding weights initialized from $\mathcal{N}(0, 0.02^2)$.
- Residual output projections (`attn.o_proj`, `mlp.down_proj`) scaled by $0.02 / \sqrt{2 \cdot n_{\text{layers}}}$ to keep residual variance stable at depth.
- Zero-initialize biases (if any; prefer bias-free linear layers).

---

## 3. Multi-Stage Training Lifecycle

Every model tier progresses through five auditable checkpoints:

```mermaid
flowchart LR
    R["1. random-init<br/>(Verified weights)"] --> B["2. base<br/>(General tech + AOSP + code)"]
    B --> D["3. domain<br/>(Phone + AAOS logs & docs)"]
    D --> I["4. instruct (SFT)<br/>(12 diagnostic tasks, JSON)"]
    I --> G["5. reasoning<br/>(Verifiable rewards / GRPO)"]
    G --> X["6. deployment<br/>(Quantized export)"]
```

### Stage 1 & 2: Base Pretraining (`autolog-r1-base`)
- **Objective:** Standard causal next-token prediction:

$$\mathcal{L}_{\text{LM}} = -\sum_{t=1}^{T} \log P(x_t \mid x_1, \ldots, x_{t-1})$$

- **Input:** Sequence-packed corpus of AOSP/Linux docs, Java/Kotlin/C/C++ code, general technical writing, and sanitized Android logs separated by `<|eos|>`.
- **Goal:** Build strong representations of Android framework semantics, stack traces, identifiers, and temporal log structure.

### Stage 3: Domain Adaptation (`autolog-r1-domain`)
- **Objective:** Continued causal LM training with a lower learning rate on a higher concentration of real sanitized Android logs (both `android_phone` and `android_automotive`), Domain Pack event definitions, and issue reports.
- **Goal:** Sharpen cross-platform subsystem knowledge (Bluetooth, Wi-Fi, App Lifecycle, DCSM, USB, Projection, Audio) without overfitting to duplicated traces.

### Stage 4: Diagnostic Instruction Fine-Tuning (`autolog-r1-instruct`)
- **Objective:** Supervised Fine-Tuning (SFT) over structured diagnostic examples, with cross-entropy **loss masked to 0** on all prompt tokens prior to `<|diagnosis|>`.
- **Task Taxonomy (`T001`–`T012`):**

| Task ID | Task | Target Output |
| --- | --- | --- |
| `T001` | Log classification | Android domain / component |
| `T002` | Event extraction | Normalized event list |
| `T003` | Use-case recognition | Canonical `use_case` ID |
| `T004` | Journey reconstruction | Ordered event/stage sequence |
| `T005` | Outcome classification | `SUCCESS` / `FAILED` / `IN_PROGRESS` / `UNKNOWN` |
| `T006` | Failure-stage identification | Exact failing stage |
| `T007` | Error correlation | Related error cluster |
| `T008` | Root-cause analysis | Qualified hypothesis (never overclaimed) |
| `T009` | Evidence extraction | Exact input `line_id` citations |
| `T010` | Unknown / confounder detection | Calibrated abstention (`UNKNOWN`) |
| `T011` | Regression comparison | Cross-version behavior diff |
| `T012` | End-to-end diagnostic report | Full schema-valid JSON report |

- **Auditable reasoning policy:** Do **not** train opaque or verbose hidden chain-of-thought as a product requirement. Train concise, structured, evidence-grounded explanations with explicit `unknowns`.

### Stage 5: Verifiable-Reward Optimization (`autolog-r1-reasoning`)
Do **not** begin with RL. Introduce GRPO-style or similar verifiable-reward optimization only after SFT and the deterministic validator are reliable.

Because every diagnostic field can be scored programmatically against ground truth and the input log window, the reward function is fully verifiable:

$$R = 0.25 R_u + 0.20 R_s + 0.15 R_f + 0.20 R_e + 0.10 R_j + 0.10 R_a - P_{\text{halluc}}$$

Where:
- $R_u$: Use-case accuracy
- $R_s$: Status accuracy (`SUCCESS` / `FAILED` / `IN_PROGRESS` / `UNKNOWN`)
- $R_f$: Failure-stage & error-code accuracy (when `FAILED`)
- $R_e$: Evidence F1 (exact `line_id` precision & recall against ground truth)
- $R_j$: Strict JSON & schema validity
- $R_a$: Correct abstention on ambiguous/incomplete/negative traces
- $P_{\text{halluc}}$: Hard penalty for citing nonexistent `line_id`s, inventing events, or contradicting authoritative deterministic state

*(Weights are starting hypotheses to be tuned via held-out ablation experiments.)*

---

## 4. Compute Budgets & Hardware Strategy

Dense Transformer pretraining FLOPs follow the standard planning approximation:

$$C \approx 6 N D$$

where $N$ is parameter count and $D$ is total training tokens.

### Staged Experimental Token Budgets

| Milestone | Model Tier | Approx. Tokens ($D$) | Purpose |
| --- | --- | --- | --- |
| Pipeline smoke test | `50M` | 10M – 50M | Prove data pipeline, loss convergence, checkpointing, generation |
| Small-model validation | `50M` – `100M` | 100M – 500M | Validate tokenizer, corpus mixture, SFT & validator end-to-end |
| Compact production run | `150M` – `300M` | 2B – 6B | Train practical CLI / CI / edge diagnostic model |
| Early large-scale run | `1.5B` | 1B – 3B | Verify multi-GPU stability & scaling slope |
| Full target pretraining | `1.5B` | 20B – 30B | Full base capability ($C \approx 2.7 \times 10^{20}$ FLOPs at 30B tokens) |

*Never pad the corpus with duplicated logs simply to hit a token budget.*

### Local Development vs. Multi-GPU Scaling
- **Local Workstation (RTX A2000 12GB — Ampere):**
  - Supports BF16 + TF32 natively.
  - Ideal for: tokenizer training, data processing, `50M` pretraining/SFT runs (with gradient accumulation & activation checkpointing), evaluation, and quantized inference benchmarking.
- **Multi-GPU / Cloud (PyTorch FSDP / DDP):**
  - Required for full `200M+` multi-billion-token runs and `1.5B` pretraining.
  - Size cloud runs from **measured local tokens/sec throughput**, never rough guesses.

---

## 5. Optimizer, Schedule & Checkpointing Defaults

| Hyperparameter | v0.1 Starter (`50M`) | Notes |
| --- | --- | --- |
| Optimizer | `AdamW` ($\beta_1=0.9, \beta_2=0.95, \epsilon=10^{-8}$) | Exclude `RMSNorm` weights and biases from weight decay |
| Peak learning rate | `3e-4` (pretrain) / `5e-5` (SFT) | Tune via short LR sweeps when scaling |
| Warmup | 1–2% of total steps | Linear warmup from 0 |
| LR schedule | Cosine decay to 10% of peak LR | Stable late-stage convergence |
| Weight decay | `0.1` | Standard regularization |
| Gradient clipping | Global L2 norm `1.0` | Prevents loss spikes on anomalous log bursts |
| Dropout | `0.0` (pretrain) / `0.0`–`0.05` (SFT) | Evaluate empirically on small SFT sets |
| Checkpointing | Periodic + best-val, fully resumable | Save model, optimizer, scheduler, RNG state, and exact shard/step cursor |

---

## 6. Deployment & Quantization Export

After evaluation passes on the unquantized BF16/FP16 checkpoint:
- **Workstation / CLI / CI CPU-or-GPU:** Export to FP16 or INT8/INT4 quantized artifacts (e.g., GGUF / ONNX Runtime / PyTorch `torchao`) for sub-second diagnostic latency on developer laptops and CI runners.
- **Server / Fleet Backend:** Serve via batched inference endpoint behind the deterministic Evidence Validator.
- **On-Device (Optional):** Only deploy compact quantized checkpoints (`50M`–`200M` INT4) on-device if memory/thermal budgets are validated against target phone or HU constraints.
- Every quantized export must pass a **quantization regression check** (no meaningful drop in JSON validity, evidence precision, or false-positive rate).

---

## 7. v0.1 Model & Training Exit Criteria

Before declaring v0.1 ready to scale:

- [ ] `AutoLogR1` builds cleanly from `configs/model/autolog_50m.yaml` and passes parameter-count, causal-mask, and forward/backward unit tests.
- [ ] Local training run on RTX A2000 completes cleanly in BF16 with monotonically decreasing training loss and logged validation perplexity.
- [ ] Checkpoint save + exact resume reproduces training state without loss discontinuity.
- [ ] SFT pass produces valid `<|json_start|>...<|json_end|>` outputs on held-out phone and automotive starter fixtures.
- [ ] Measured tokens/sec and peak VRAM are recorded to inform scaling plans.
