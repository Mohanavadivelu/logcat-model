# AutoLog-R1 Small Language Model Specification

**Status:** Current (matches implemented v0.2 codebase)  
**Parent document:** [system-architecture.md](./system-architecture.md)  
**Related:** [model-and-training.md](./model-and-training.md), [data-flow-walkthrough.md](./data-flow-walkthrough.md), [data-and-tokenization.md](./data-and-tokenization.md)  
**Scope:** Detailed technical specification of the scratch-trained **AutoLog-R1** small decoder-only Transformer—covering its internal building blocks, exact tensor shapes, exact parameter math (`42,082,816` verified parameters for the `50M` starter tier), learning regimes, generation loop, and observed GPU footprint.

---

## 1. Why a Small, Specialized Language Model?

General-purpose LLMs (70B+ parameters) are expensive to run, require cloud APIs that raise privacy concerns for proprietary Android/OEM logs, and still hallucinate line numbers or root causes.

**AutoLog-R1** takes the opposite approach: train a **compact, scratch-initialized decoder-only Transformer** specifically on Android systems, logs, and structured diagnostic JSON:

| Property | Benefit for Android Diagnostics |
| --- | --- |
| **Compact footprint (`50M` → `200M` → `1.5B` ceiling)** | Trains and iterates locally on a single GPU; deploys on developer laptops, CI runners, fleet servers, or quantized edge hardware. |
| **Trained from random initialization** | Full control over vocabulary (32K Android/log-aware Byte-Level BPE), special tokens (`<\|log\|>`, `<\|event\|>`, `<\|diagnosis\|>`), licensing, and data provenance. |
| **Domain-focused capacity** | Parameters are spent on Android framework semantics, stack traces, temporal deltas, and structured JSON—not unrelated general-knowledge trivia. |
| **Bounded responsibility** | Paired with a deterministic Journey Engine and Six-Gate Evidence Validator; the model interprets messy/unseen logs and proposes hypotheses, while deterministic software enforces state truth and exact `line_id` grounding. |

---

## 2. Internal Architecture & Tensor Flow

Every AutoLog-R1 tier (`50M`, `200M`, `1.5B`) uses the exact same custom PyTorch decoder-only Transformer architecture implemented in [`autolog/model/`](../autolog/model/):

```mermaid
flowchart TD
    IN["input_ids<br/>[B, T] int64"]
    EMB["tok_embeddings (nn.Embedding)<br/>32,000 x d_model<br/>-> [B, T, d_model]"]
    ROPE["RotaryEmbedding (RoPE)<br/>precomputed (cos, sin)<br/>[1, 1, T, head_dim]"]

    subgraph Block ["TransformerBlock x N_layers (optional grad checkpointing)"]
        N1["Pre-RMSNorm<br/>[B, T, d_model]"]
        ATTN["CausalSelfAttention<br/>Q/K/V proj -> RoPE(Q,K) -> Causal SDPA -> O proj<br/>[B, T, d_model]"]
        ADD1["Residual Add (+)"]
        N2["Pre-RMSNorm<br/>[B, T, d_model]"]
        MLP["SwiGLU FFN<br/>down_proj(SiLU(gate_proj(x)) * up_proj(x))<br/>[B, T, d_ff] -> [B, T, d_model]"]
        ADD2["Residual Add (+)"]
    end

    NF["Final RMSNorm<br/>[B, T, d_model]"]
    HEAD["lm_head (Linear, weight-tied at <=200M)<br/>d_model -> 32,000<br/>-> logits [B, T, 32,000]"]

    IN --> EMB --> N1
    ROPE -.-> ATTN
    N1 --> ATTN --> ADD1
    EMB --> ADD1
    ADD1 --> N2 --> MLP --> ADD2
    ADD1 --> ADD2
    ADD2 --> NF --> HEAD
```

---

## 3. Module-by-Module Implementation Details

### 3.1 Configuration ([`autolog/model/config.py`](../autolog/model/config.py))
`AutoLogConfig` loads directly from YAML (`configs/model/autolog_50m.yaml`, `autolog_200m.yaml`, `autolog_1_5b.yaml`) and validates structural invariants at construction time:
- `hidden_size % n_heads == 0`
- `head_dim = hidden_size // n_heads` must be **even** (required for pairwise RoPE rotations)

### 3.2 Input Embeddings & Weight Tying ([`autolog/model/model.py`](../autolog/model/model.py))
- Maps token IDs from the 32,000-token Byte-Level BPE vocabulary ([`tokenizer/tokenizer_utils.py`](../tokenizer/tokenizer_utils.py)) into `d_model`-dimensional vectors.
- **Weight tying (`tie_embeddings: true`):** Shares the exact parameter tensor between `tok_embeddings.weight` and `lm_head.weight` on compact models (`50M`, `200M`), saving `16.38M` parameters on the `50M` tier without hurting small-model perplexity.
- **Optimizer safety:** [`build_adamw()`](../autolog/training/optimizer.py) deduplicates tied weights by `id(param)` so shared parameters are never updated twice.

### 3.3 Pre-Norm `RMSNorm` ([`autolog/model/embeddings.py`](../autolog/model/embeddings.py))
Normalizes activations before both attention and SwiGLU sublayers (Pre-LN layout for stable scratch training):

$$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}} \odot g$$

- Computes the RMS denominator in **FP32** before casting back to BF16/FP16 to prevent numerical underflow during mixed-precision training.
- Excluded from AdamW weight decay (`param.ndim < 2`).

### 3.4 Rotary Positional Embeddings — `RoPE` ([`autolog/model/embeddings.py`](../autolog/model/embeddings.py))
- Encodes token position by rotating query (`q`) and key (`k`) head vectors using sinusoidal frequencies $\theta_j = 10000^{-2j / d_{\text{head}}}$.
- **Why RoPE fits Android logs:** Diagnostic reasoning depends heavily on *relative distance* between events (e.g., correlating `Pairing initiated` with `Pairing timeout` 4 lines or 40 lines later). RoPE injects relative position directly into attention dot products and extends dynamically if a sequence exceeds the initial cache length.

### 3.5 Causal Multi-Head Self-Attention ([`autolog/model/attention.py`](../autolog/model/attention.py))
- Four bias-free linear projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`), reshaped to `[B, n_heads, T, head_dim]`.
- Uses PyTorch's fused `F.scaled_dot_product_attention` (Flash/Memory-Efficient attention on CUDA):
  - **Packed pretraining (`attention_mask=None`):** Runs with `is_causal=True` directly.
  - **Dynamic-padded SFT (`attention_mask=[B, T]`):** Builds a **NaN-safe combined mask**:
    ```python
    combined_mask = (causal & key_valid) | diag
    ```
    where `causal` is lower-triangular (`[1, 1, T, T]`), `key_valid` masks out `<|pad|>` keys (`[B, 1, 1, T]`), and `| diag` ensures padded query rows never have an all-`-inf` softmax (preventing NaN gradients while padded target positions remain ignored via `ignore_index=-100`).
- **Causal guarantee:** Verified by unit test (`test_forward_shapes_and_strict_causal_masking`) proving mutating any future token at index `>= k` causes **zero** change to logits at indices `< k`.

### 3.6 `SwiGLU` Feed-Forward Block ([`autolog/model/transformer_block.py`](../autolog/model/transformer_block.py))
Replaces the classic two-matrix ReLU/GELU MLP with a bias-free gated linear unit:

$$\text{SwiGLU}(x) = W_{\text{down}}\big(\text{SiLU}(W_{\text{gate}} x) \odot W_{\text{up}} x\big)$$

- Uses three weight matrices of size `d_model × d_ff` (`512 × 1408` on `50M`), where `d_ff ≈ 2.75 × d_model` (rounded to a multiple of 64 for GPU Tensor Core efficiency), matching the parameter count of a standard `4d` MLP while delivering stronger convergence per FLOP.

### 3.7 Scratch Weight Initialization ([`autolog/model/initialization.py`](../autolog/model/initialization.py))
- All `Linear` and `Embedding` weights are initialized from $\mathcal{N}(0, 0.02^2)$.
- Residual output projections (`attn.o_proj` and `mlp.down_proj`) are scaled down by $1 / \sqrt{2 \cdot n_{\text{layers}}}$ so residual stream variance remains bounded as depth grows from 8 layers (`50M`) to 28 layers (`1.5B`).

### 3.8 Gradient Checkpointing ([`autolog/model/model.py`](../autolog/model/model.py))
- Controlled via `config.gradient_checkpointing` (enabled in `configs/training/smoke_test.yaml`).
- Recomputes per-block activations during the backward pass (`torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`), cutting activation VRAM dramatically so the full 42M model trains comfortably in **< 1 GB VRAM** alongside an active Android emulator.

---

## 4. Exact Parameter Count Breakdown

### 4.1 Verified `autolog-r1-50m` (`configs/model/autolog_50m.yaml`)

| Component | Shape / Formula | Parameters | Share |
| --- | --- | ---: | ---: |
| `tok_embeddings` *(tied with `lm_head`)* | `32,000 × 512` | 16,384,000 | 38.9% |
| Attention (`q, k, v, o`) per layer | `4 × (512 × 512)` | 1,048,576 | — |
| SwiGLU (`gate, up, down`) per layer | `3 × (512 × 1,408)` | 2,162,688 | — |
| `attn_norm` + `mlp_norm` per layer | `2 × 512` | 1,024 | — |
| **8 × `TransformerBlock` subtotal** | `8 × 3,212,288` | **25,698,304** | **61.1%** |
| Final `norm` | `512` | 512 | <0.01% |
| **Total Unique Parameters (Exact)** | `16,384,000 + 25,698,304 + 512` | **42,082,816** | **100%** |

*(Verified programmatically in `tests/test_model.py` and in our live CUDA smoke test: `num_parameters: 42082816`.)*

### 4.2 Scaling Ladder Across Configured Tiers

| Tier Config | Layers | `d_model` | Heads | `d_ff` | Tied Emb | Exact Unique Params | Target Deployment |
| --- | ---: | ---: | ---: | ---: | :---: | ---: | --- |
| [`autolog_50m.yaml`](../configs/model/autolog_50m.yaml) | 8 | 512 | 8 | 1,408 | Yes | **42.08M** | Local dev, 4–12 GB GPU iteration, edge/CLI prototype |
| [`autolog_200m.yaml`](../configs/model/autolog_200m.yaml) | 16 | 896 | 14 | 2,432 | Yes | **~184.7M** | Workstation CLI, CI farms, compact production server |
| [`autolog_1_5b.yaml`](../configs/model/autolog_1_5b.yaml) | 28 | 2,048 | 16 | 5,504 | No | **~1.55B** | Cloud / multi-GPU fleet analytics server |

---

## 5. How the Model Learns (Three Training Regimes)

### 5.1 Stage 1 — Causal Next-Token Pretraining ([`autolog/training/trainer.py`](../autolog/training/trainer.py))
- **Data:** Variable-length Android docs, code, and sanitized logs packed with `<|eos|>` separators into fixed `[N, seq_len + 1]` shards ([`sequence_packer.py`](../autolog/data/sequence_packer.py)).
- **Alignment:** `input_ids = block[:-1]`, `targets = block[1:]`.
- **Loss:** Standard cross-entropy over every position, with AdamW (`betas=(0.9, 0.95)`, `weight_decay=0.1` on 2D+ weights only), linear warmup + cosine LR decay ([`scheduler.py`](../autolog/training/scheduler.py)), global gradient clipping (`1.0`), and BF16 autocast on CUDA.

### 5.2 Stage 2 — Diagnostic Supervised Fine-Tuning ([`autolog/instruction/sft_train.py`](../autolog/instruction/sft_train.py))
- **Data:** Structured `DiagnosticSample` JSONL traces serialized into our special-token prompt format (`<|log|>`, `<|event|>`, `<|assistant|><|diagnosis|><|json_start|>{...}<|json_end|><|eos|>`).
- **Prompt-loss masking:** Every target token prior to `<|diagnosis|>` is set to `IGNORE_INDEX = -100` ([`tokenize_sft_sample()`](../autolog/data/dataset_builder.py)), so the model devotes 100% of SFT gradient updates to outputting accurate, schema-valid JSON diagnoses rather than memorizing log headers.
- **Target-preserving truncation:** If a log window exceeds `max_seq_len`, old/middle prompt lines are trimmed first so `<|diagnosis|>` and the target JSON are never silently cut off.

### 5.3 Stage 3 — Verifiable-Reward Reasoning ([`autolog/instruction/reward_functions.py`](../autolog/instruction/reward_functions.py))
- Planned after SFT + evaluation datasets reach sufficient volume.
- Scores candidate JSON outputs programmatically with zero LLM-as-judge noise:

$$R = 0.25 R_u + 0.20 R_s + 0.15 R_f + 0.20 R_e + 0.10 R_j + 0.10 R_a - P_{\text{halluc}}$$

- Strongly penalizes hallucinated `line_id`s (`-0.5`) and invented use-case identifiers (`-0.25`).

---

## 6. Autoregressive Decoding & Safety Boundary

During inference ([`autolog/inference/generate.py`](../autolog/inference/generate.py)):
1. Prompt ends with `<|assistant|><|diagnosis|><|json_start|>`, priming the model directly into JSON generation.
2. Default decoding is **greedy (`temperature=0.0`)** for reproducible diagnostics; `temperature > 0` with optional `top_k` sampling is supported for reward rollouts or exploration.
3. Context is clamped to `tokens[:, -model.config.max_seq_len:]` and stops as soon as `<|eos|>` is emitted or `max_new_tokens` is reached.
4. **Hard safety handoff:** Raw model output is **never** returned directly to the user—it always passes through the Six-Gate [`EvidenceValidator`](../autolog/diagnostics/evidence_validator.py), which checks JSON syntax, taxonomy, exact `line_id` existence, evidence grounding, deterministic state consistency, and confidence/overclaim rules.

---

## 7. Observed Local Hardware Benchmark & Verification

Measured directly on the local development laptop (**NVIDIA GeForce RTX 3050 Ti Laptop GPU, 4 GB VRAM**, running concurrently with an active Android API 37 Pixel 8 emulator):

- **Command:** `python -m autolog.training.pretrain --smoke-test --max-steps 6`
- **Model:** `autolog-r1-50m` (`42,082,816` parameters)
- **Precision & Memory Config:** `dtype: bf16`, `seq_len: 256`, `micro_batch_size: 1`, `gradient_accumulation_steps: 4`, `gradient_checkpointing: true`
- **Peak Allocated VRAM:** **828.6 MB**
- **Training Loss Progression:** `10.4192 → 9.6374 → 9.0758 → 8.8740 → 8.7301 → 8.6609`
- **Validation Loss / Perplexity:** Step 3: `8.8422` (`ppl 6920.23`) → Step 6: `8.5592` (`ppl 5214.58`)

### Automated Model Verification Suite ([`tests/test_model.py`](../tests/test_model.py) & [`tests/test_instruction_and_eval.py`](../tests/test_instruction_and_eval.py))
- Exact `autolog_50m.yaml` parameter count and tied-embedding pointer identity
- Strict causal-attention invariance (mutating future tokens leaves past logits unchanged within `1e-5`)
- NaN-free forward/backward pass with padding masks and gradient checkpointing enabled
- Bit-identical checkpoint save/reload (including optimizer, scheduler, and RNG states)
- Decreasing loss verified for both causal pretraining (`Trainer`) and prompt-masked SFT (`SFTTrainer`)

---

## 8. Running AutoLog-R1 on Ollama & LM Studio (GGUF Export)

Because `AutoLogR1` uses standard Llama-family blocks (Pre-`RMSNorm`, bias-free Q/K/V/O, `SwiGLU`, and half-split `RoPE`), checkpoints export directly to Hugging Face `LlamaForCausalLM` without weight permutation:

1. **Export PyTorch checkpoint → Hugging Face (`model.safetensors` + `config.json` + `Modelfile.ollama`):**
   ```powershell
   python -m deployment.export_hf --checkpoint checkpoints/smoke_test/ckpt_step_6.pt --tokenizer checkpoints/smoke_test/tokenizer.json --output-dir exports/autolog-50m-hf --dtype fp16
   ```
2. **Convert to `.gguf` with `llama.cpp`:**
   ```powershell
   python convert_hf_to_gguf.py exports/autolog-50m-hf --outfile exports/autolog-50m-hf/autolog-r1-50m-fp16.gguf --outtype f16
   ```
3. **Import into Ollama or LM Studio:**
   - **Ollama:** `ollama create autolog-r1-50m -f exports/autolog-50m-hf/Modelfile.ollama`
   - **LM Studio:** Load the `.gguf` file and enable its local OpenAI-compatible server (`http://localhost:1234/v1`).
4. **Run with Full PII Redaction & Six-Gate Validation (Recommended):**
   ```powershell
   # Via Ollama
   python -m autolog.inference.cli --profile android-phone --adb --ollama-model autolog-r1-50m

   # Via LM Studio
   python -m autolog.inference.cli --profile android-phone --file logcat.txt --lmstudio-model autolog-r1-50m
   ```
