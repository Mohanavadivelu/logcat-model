# End-to-End Data Flow & Transformation Walkthrough

**Status:** Current (matches implemented v0.2 codebase)  
**Parent document:** [system-architecture.md](./system-architecture.md)  
**Scope:** Concrete, step-by-step walkthrough showing what enters the system, which component receives it, how the data transforms at every hop (with exact types and payloads), and how the final validated diagnostic output is generated.

---

## 1. End-to-End Pipeline Overview

Every Android diagnostic run—whether from a saved log file, a live smartphone, a Pixel emulator, or an Android Automotive OS (AAOS) infotainment head unit—travels through the same **eight-stage hybrid pipeline** orchestrated by [`HybridDiagnosticPipeline`](../autolog/inference/diagnostic_pipeline.py):

```mermaid
flowchart TD
    S0["Stage 0: Raw Input<br/>(list of raw Logcat / dmesg strings)"]
    S1["Stage 1: Log Parser<br/>autolog/data/log_parser.py<br/>-> List[LogRecord]"]
    S2["Stage 2: PII & Secret Sanitizer<br/>autolog/data/sanitizer.py<br/>-> Sanitized List[LogRecord]"]
    S3["Stage 3: Domain Pack Event Normalizer<br/>autolog/diagnostics/pack_loader.py<br/>+ event_normalizer.py<br/>-> NormalizationOutput"]
    S4["Stage 4: Deterministic Journey Engine<br/>autolog/diagnostics/usecase_engine.py<br/>-> List[JourneyResult]"]
    S5["Stage 5: Prompt Serializer & BPE Tokenizer<br/>autolog/data/dataset_builder.py<br/>+ tokenizer/tokenizer_utils.py<br/>-> Prompt str -> Token IDs [1, T]"]
    S6["Stage 6: Small Language Model (AutoLogR1)<br/>autolog/model/model.py<br/>+ autolog/inference/generate.py<br/>-> Raw JSON text"]
    S7["Stage 7: Six-Gate Evidence Validator<br/>autolog/diagnostics/evidence_validator.py<br/>-> ValidatedDiagnosticReport"]
    S8["Stage 8: Final Output / Feedback<br/>CLI JSON report OR<br/>ADB Collector JSONL training splits"]

    S0 --> S1 --> S2
    S2 --> S3
    S2 --> S5
    S2 --> S7
    S3 --> S4
    S3 --> S5
    S3 --> S7
    S4 --> S7
    S5 --> S6 --> S7 --> S8
```

> **Note on Deterministic-Only vs. Hybrid Mode:**  
> If no model checkpoint is loaded (`model=None`), Stages 5 and 6 are bypassed and [`HybridDiagnosticPipeline`](../autolog/inference/diagnostic_pipeline.py) packages the Stage 4 deterministic `JourneyResult` directly through Stage 7 (`EvidenceValidator`) into Stage 8. When a trained model and tokenizer are provided, all eight stages execute.

---

## 2. Worked Example: Tracing One Input From Start to Finish

To see every transformation concretely, we trace a single 4-line Bluetooth pairing failure captured in Android `threadtime` Logcat format (containing real PII: a MAC address and a user's Bluetooth device name).

*(The exact same stages and data structures run for an Android phone `APP_COLD_START` or `WIFI_NETWORK_CONNECT` trace—only the active Domain Pack profile changes from `android-automotive` to `android-phone`.)*

---

### Stage 0 — Raw Input Acquisition

- **Entry Components:**
  - Offline log file or live ADB capture: [`autolog/inference/cli.py`](../autolog/inference/cli.py) (`main`, `capture_adb_logcat`)
  - Automated dataset capture: [`autolog/data/adb_collector.py`](../autolog/data/adb_collector.py) (`collect_adb_dataset`)
  - Programmatic API: [`HybridDiagnosticPipeline.analyze_lines()`](../autolog/inference/diagnostic_pipeline.py)
- **Input Form:** `Iterable[str]` (raw UTF-8 lines straight from `adb logcat -d -v threadtime`, a `.log` file, or kernel `dmesg`).

```text
--------- beginning of main
03-14 10:15:00.000  1402  1450 I DCSM: Bluetooth discovery started
03-14 10:15:01.000  2140  2188 I Bluetooth: Device discovered A4:5E:60:11:22:33 device_name="Alex's Pixel"
03-14 10:15:02.000  2140  2188 I Bluetooth: Pairing initiated A4:5E:60:11:22:33
03-14 10:15:17.000  2140  2188 E Bluetooth: Pairing timeout A4:5E:60:11:22:33
```

---

### Stage 1 — Log Parsing & Relative Timestamp Normalization

- **Component:** [`autolog/data/log_parser.py`](../autolog/data/log_parser.py) → `parse_log_lines(lines, start_line_id=101)` (optionally followed by `fold_bursts()` and `segment_windows()`).
- **Input Form:** `Iterable[str]`
- **Transformations Applied:**
  1. Tracks `--------- beginning of main` header to set `buffer="main"` and drops the header line itself.
  2. Parses `threadtime` (also supports `brief`, `time`, `dmesg`, and `[+ms]` formats) into typed fields (`pid`, `tid`, `level`, `tag`, `message`).
  3. Assigns **immutable monotonic `line_id`s** (`101, 102, 103, 104`) that every downstream component uses for evidence citation.
  4. Converts wall-clock timestamps to window-relative `timestamp_ms` (`0, 1000, 2000, 17000`) and inter-line `delta_ms` (`0, 1000, 1000, 15000`), clamping negative NTP/NITZ clock jumps cleanly with `clock_adjusted=True`.
- **Output Form:** `List[LogRecord]`

```json
[
  {"line_id": 101, "timestamp_ms": 0,     "delta_ms": 0,     "buffer": "main", "pid": 1402, "tid": 1450, "level": "I", "tag": "DCSM",      "message": "Bluetooth discovery started"},
  {"line_id": 102, "timestamp_ms": 1000,  "delta_ms": 1000,  "buffer": "main", "pid": 2140, "tid": 2188, "level": "I", "tag": "Bluetooth", "message": "Device discovered A4:5E:60:11:22:33 device_name=\"Alex's Pixel\""},
  {"line_id": 103, "timestamp_ms": 2000,  "delta_ms": 1000,  "buffer": "main", "pid": 2140, "tid": 2188, "level": "I", "tag": "Bluetooth", "message": "Pairing initiated A4:5E:60:11:22:33"},
  {"line_id": 104, "timestamp_ms": 17000, "delta_ms": 15000, "buffer": "main", "pid": 2140, "tid": 2188, "level": "E", "tag": "Bluetooth", "message": "Pairing timeout A4:5E:60:11:22:33"}
]
```

---

### Stage 2 — Session-Consistent PII & Secret Redaction

- **Component:** [`autolog/data/sanitizer.py`](../autolog/data/sanitizer.py) → `SessionSanitizer` / `sanitize_records(records)` + verification via `scan_for_pii(text)`.
- **Input Form:** `Sequence[LogRecord]`
- **Transformations Applied:**
  1. Strips non-reversible secrets (`Bearer ...`, `api_key=...`, `password=...`) → `<SECRET>`.
  2. Pseudonymizes PII **consistently within the session** so identical entities keep the same placeholder across lines (`A4:5E:60:11:22:33` maps to `<MAC_1>` on lines 102, 103, and 104; a second MAC would map to `<MAC_2>`).
  3. Redacts `"Alex's Pixel"` → `"<BT_NAME_1>"`, and likewise handles BSSIDs, SSIDs, VINs, IMEIs, phone numbers, emails, GPS coordinates, and IPv4 addresses (preserving `127.0.0.1`).
  4. Leaves `line_id`, `timestamp_ms`, `level`, and `tag` untouched.
- **Output Form:** Sanitized `List[LogRecord]`

```json
[
  {"line_id": 101, "timestamp_ms": 0,     "level": "I", "tag": "DCSM",      "message": "Bluetooth discovery started"},
  {"line_id": 102, "timestamp_ms": 1000,  "level": "I", "tag": "Bluetooth", "message": "Device discovered <MAC_1> device_name=\"<BT_NAME_1>\""},
  {"line_id": 103, "timestamp_ms": 2000,  "level": "I", "tag": "Bluetooth", "message": "Pairing initiated <MAC_1>"},
  {"line_id": 104, "timestamp_ms": 17000, "level": "E", "tag": "Bluetooth", "message": "Pairing timeout <MAC_1>"}
]
```

> **Fork Point:** From Stage 2 onward, the sanitized `LogRecord`s fan out to **three** consumers:
> 1. **Stage 3 (`EventNormalizer`)** for deterministic event extraction.
> 2. **Stage 5 (`serialize_diagnostic_prompt`)** so the small model always sees raw sanitized logs (enabling generalization to unseen OEM tags).
> 3. **Stage 7 (`EvidenceValidator`)** as the ground-truth set of valid `line_id`s (`{101, 102, 103, 104}`).

---

### Stage 3 — Layered Domain Pack Loading & Event Normalization

- **Components:**
  - [`autolog/diagnostics/pack_loader.py`](../autolog/diagnostics/pack_loader.py) → `load_domain_pack("android-automotive")` resolves inheritance chain `("android-core", "android-automotive")` from [`packs/android-core/`](../packs/android-core/) and [`packs/android-automotive/`](../packs/android-automotive/) into a `ResolvedDomainPack`.
  - [`autolog/diagnostics/event_normalizer.py`](../autolog/diagnostics/event_normalizer.py) → `EventNormalizer(pack).normalize(sanitized_records)`.
- **Input Form:** Sanitized `Sequence[LogRecord]` + `ResolvedDomainPack`
- **Transformations Applied:**
  1. Matches each `LogRecord` against compiled YAML event rules (`tags`, `levels`, `regex` over redacted messages).
  2. Extracts named regex capture groups into `correlation` keys (e.g., `mac -> "<MAC_1>"`) and structured `attributes` (e.g., `error_code -> "PAIRING_TIMEOUT"`).
  3. Preserves `source_line_ids` so every normalized event links straight back to its raw log line.
  4. Records any non-matching log tags in `unmapped_tags` (for OOD telemetry and future OEM adapter authoring).
- **Output Form:** `NormalizationOutput(events=Tuple[NormalizedEvent, ...], unmapped_tags=Tuple[str, ...])`

```json
{
  "events": [
    {"event": "BT_DISCOVERY_STARTED", "domain": "BLUETOOTH", "timestamp_ms": 0,     "source_line_ids": [101], "rule_id": "auto_dcsm_bt_discovery_started", "correlation": {}},
    {"event": "BT_DEVICE_DISCOVERED", "domain": "BLUETOOTH", "timestamp_ms": 1000,  "source_line_ids": [102], "rule_id": "core_bt_device_discovered",      "correlation": {"mac": "<MAC_1>"}},
    {"event": "BT_PAIRING_STARTED",   "domain": "BLUETOOTH", "timestamp_ms": 2000,  "source_line_ids": [103], "rule_id": "core_bt_pairing_started",        "correlation": {"mac": "<MAC_1>"}},
    {"event": "BT_PAIRING_FAILED",    "domain": "BLUETOOTH", "timestamp_ms": 17000, "source_line_ids": [104], "rule_id": "core_bt_pairing_timeout",        "correlation": {"mac": "<MAC_1>"}, "attributes": {"error_code": "PAIRING_TIMEOUT"}}
  ],
  "unmapped_tags": []
}
```

---

### Stage 4 — Deterministic Journey Correlation & State Evaluation

- **Component:** [`autolog/diagnostics/usecase_engine.py`](../autolog/diagnostics/usecase_engine.py) → `JourneyEngine(pack).evaluate(events, window_end_ms=17000)`.
- **Input Form:** `Sequence[NormalizedEvent]` + `window_end_ms: int`
- **Transformations Applied:**
  1. Matches events against every `UseCaseSpec` state machine loaded in the active pack (`APP_COLD_START`, `BLUETOOTH_DEVICE_PAIRING`, `BT_PROFILE_CONNECT`, etc.).
  2. Attaches unkeyed precursor start events (`BT_DISCOVERY_STARTED` at line 101) to the keyed entity journey (`<MAC_1>`) once a MAC appears on line 102.
  3. Tracks concurrent entities independently (e.g., `<MAC_1>` and `<MAC_2>` never collide).
  4. Checks `negative_guards` (suppressing confounders like `BT_AUTO_RECONNECT_TRIGGERED` or `WIFI_BACKGROUND_SCAN_ONLY`).
  5. Evaluates `failure_events`, `cancellation_events`, `success_events`, and stage-gated `timeout_rules` (only firing timeouts if `window_end_ms - stage_start_ms >= after_ms` and `require_stage_entered` is satisfied).
- **Output Form:** `List[JourneyResult]`

```json
[
  {
    "use_case": "BLUETOOTH_DEVICE_PAIRING",
    "domain": "BLUETOOTH",
    "correlation_id": "<MAC_1>",
    "status": "FAILED",
    "failure_stage": "PAIRING",
    "error_code": "PAIRING_TIMEOUT",
    "stages_reached": ["DISCOVERY", "PAIRING"],
    "evidence": [
      {"line_id": 101, "supports": "BT_DISCOVERY_STARTED"},
      {"line_id": 102, "supports": "BT_DEVICE_DISCOVERED"},
      {"line_id": 103, "supports": "BT_PAIRING_STARTED"},
      {"line_id": 104, "supports": "BT_PAIRING_FAILED"}
    ],
    "start_ms": 0,
    "end_ms": 17000
  }
]
```

This `JourneyResult` is the **authoritative deterministic state** passed to Stage 7 (`EvidenceValidator`).

---

### Stage 5 — Prompt Serialization & Byte-Level BPE Tokenization

- **Components:**
  - [`autolog/data/dataset_builder.py`](../autolog/data/dataset_builder.py) → `serialize_diagnostic_prompt(sample, include_target=False)`
  - [`tokenizer/tokenizer_utils.py`](../tokenizer/tokenizer_utils.py) → `AutoLogTokenizer.encode(prompt)`
- **Input Form:** `DiagnosticSample` (wrapping metadata + sanitized `LogRecord`s + `NormalizedEvent`s)
- **Transformations Applied:**
  1. Serializes metadata, raw log lines (`<|log|>`), and normalized events (`<|event|>`) into the canonical structured prompt ending right at `<|assistant|><|diagnosis|><|json_start|>`.
  2. Encodes the prompt with the 32K Byte-Level BPE tokenizer where each of the 15 reserved special tokens maps to a single guaranteed token ID (zero `<|unk|>` failures on arbitrary hex, stack traces, or Unicode).
  3. Wraps token IDs into a `torch.long` tensor of shape `[1, T]`.

**Intermediate Form 5a — Serialized Prompt (`str`):**

```text
<|bos|><|system|>
Analyze the Android log sequence. Identify the use case, status, failure stage, exact evidence line IDs, and unknowns. Return schema-valid JSON only.
<|user|>
platform=android_automotive api=34 sw=HU_5.2.1
<|log|>L101 <|timestamp|>+0ms I <|component|>DCSM: Bluetooth discovery started
<|log|>L102 <|timestamp|>+1000ms I <|component|>Bluetooth: Device discovered <MAC_1> device_name="<BT_NAME_1>"
<|log|>L103 <|timestamp|>+2000ms I <|component|>Bluetooth: Pairing initiated <MAC_1>
<|log|>L104 <|timestamp|>+17000ms E <|component|>Bluetooth: Pairing timeout <MAC_1>
<|event|>BT_DISCOVERY_STARTED [L101]
<|event|>BT_DEVICE_DISCOVERED [L102]
<|event|>BT_PAIRING_STARTED [L103]
<|event|>BT_PAIRING_FAILED [L104]
<|assistant|><|diagnosis|><|json_start|>
```

**Intermediate Form 5b — Model Input Tensor (`torch.Tensor`):**

```text
input_ids: tensor([[2, 4, 318, ..., 12, 13]], dtype=torch.int64)   # shape: [1, T]
```

> **During SFT Training (Side Path):**  
> [`tokenize_sft_sample()`](../autolog/data/dataset_builder.py) appends the ground-truth JSON + `<|json_end|><|eos|>`, creates causal shifted pairs `input_ids = tokens[:-1]` and `labels = tokens[1:]`, sets `labels[:diag_idx] = -100` (`IGNORE_INDEX`) so cross-entropy loss trains **only** on the JSON diagnosis, and trims excess prompt tokens while **always preserving `<|diagnosis|>` and the target JSON**. [`collate_sft_batch()`](../autolog/instruction/sft_dataset.py) dynamically pads batches and builds `attention_mask` (`1` = real token, `0` = padding).

---

### Stage 6 — Small Language Model (`AutoLogR1`) Forward Pass & Generation

- **Components:**
  - [`autolog/model/model.py`](../autolog/model/model.py) (`AutoLogR1`) + [`embeddings.py`](../autolog/model/embeddings.py) (`RMSNorm`, `RotaryEmbedding`) + [`attention.py`](../autolog/model/attention.py) (`CausalSelfAttention`) + [`transformer_block.py`](../autolog/model/transformer_block.py) (`SwiGLU`, `TransformerBlock`)
  - [`autolog/inference/generate.py`](../autolog/inference/generate.py) → `generate_tokens()` / `generate_text()`
- **Input Form:** `input_ids` tensor `[1, T]`
- **Tensor Transformations Inside `AutoLogR1` (`autolog-r1-50m`: 8 layers, `d=512`, `h=8`, `d_ff=1408`):**
  1. **Token Embedding:** `[1, T]` → `[1, T, 512]`
  2. **Rotary Positional Embeddings (RoPE):** computes `(cos, sin)` for positions `0..T-1` (`head_dim=64`)
  3. **8 × `TransformerBlock`:**
     - Pre-`RMSNorm` → `CausalSelfAttention` (`q/k/v` projections → RoPE on `q, k` → causal `scaled_dot_product_attention` → `o_proj`) → residual add
     - Pre-`RMSNorm` → `SwiGLU` (`down_proj(silu(gate_proj(x)) * up_proj(x))`) → residual add
  4. **Final `RMSNorm` + Tied `lm_head`:** `[1, T, 512]` → `logits [1, T, 32000]`
  5. **Autoregressive Decode Loop:** takes `logits[:, -1, :]`, selects next token (`argmax` at `temperature=0.0` or top-k sample), appends to sequence, and repeats until `<|eos|>` or `max_new_tokens`.
  6. **Decode:** `tokenizer.decode(generated_ids)` restores the raw JSON continuation text, re-prefixed with `<|json_start|>`.
- **Output Form:** Raw model candidate string (`str`)

```text
<|json_start|>{"use_case":"BLUETOOTH_DEVICE_PAIRING","status":"FAILED","failure_stage":"PAIRING","error_code":"PAIRING_TIMEOUT","evidence":[{"line_id":103,"supports":"BT_PAIRING_STARTED"},{"line_id":104,"supports":"BT_PAIRING_FAILED"}],"explanation":"Discovery succeeded and pairing started for <MAC_1>, followed by a pairing timeout after 15 seconds.","root_cause_hypothesis":"Remote device did not complete bonding before the timeout window.","unknowns":["Remote device logs are not visible from head-unit Logcat."]}<|json_end|><|eos|>
```

---

### Stage 7 — Six-Gate Deterministic Evidence & Schema Validation

- **Component:** [`autolog/diagnostics/evidence_validator.py`](../autolog/diagnostics/evidence_validator.py) → `EvidenceValidator(pack).validate(...)`.
- **Inputs Received:**
  - `raw_model_output` (from Stage 6)
  - `input_logs` (sanitized `LogRecord`s from Stage 2 — ground truth for valid `line_id`s)
  - `normalized_events` & `unmapped_tags` (from Stage 3)
  - `deterministic_journeys` (authoritative `JourneyResult`s from Stage 4)
- **Six Sequential Gates:**

| Gate | What It Verifies | Failure Action |
| --- | --- | --- |
| **Gate 1** | Extracts `<\|json_start\|>...<\|json_end\|>` and parses strict JSON dict | `REJECTED_SCHEMA` (fallback to deterministic or `UNKNOWN`) |
| **Gate 2** | Checks required keys, `status` enum, types, and Domain Pack taxonomy (`use_case`, `failure_stage`, `error_code`) | `REJECTED_SCHEMA` |
| **Gate 3** | Verifies **every** `evidence[].line_id` exists in Stage 2's `{101, 102, 103, 104}` | `DOWNGRADED_TO_DETERMINISTIC` / `DOWNGRADED_TO_UNKNOWN` (0% hallucinated IDs) |
| **Gate 4** | Requires non-empty evidence on `SUCCESS`/`FAILED`; verifies cited canonical events actually occurred on the cited line | `DOWNGRADED_TO_DETERMINISTIC` / `DOWNGRADED_TO_UNKNOWN` |
| **Gate 5** | Cross-checks model `status` and `failure_stage` against Stage 4's authoritative `JourneyResult` | `DOWNGRADED_TO_DETERMINISTIC` (overrides with deterministic state) |
| **Gate 6** | Strips any uncalibrated model-emitted `confidence` → `None`; adds uncertainty note if a `FAILED` hypothesis has empty `unknowns` | Annotates `validation.issues` (never silently overclaims) |

#### Example Contrast: Valid Output vs. Hallucinated/Contradictory Output
- **Happy Path (our example above):** All 6 gates pass → `validation.status = "PASSED"`, `authoritative_source = "hybrid"`.
- **What if the model wrongly claimed `"status": "SUCCESS"`?** Gate 5 catches the contradiction against Stage 4 (`FAILED / PAIRING_TIMEOUT`), sets `validation.status = "DOWNGRADED_TO_DETERMINISTIC"`, replaces the verdict with the verified deterministic failure, and logs the exact disagreement in `validation.issues`.
- **What if the model cited `line_id: 999`?** Gate 3 blocks it immediately—no nonexistent `line_id` ever reaches the final output.
- **What if logs come from an unseen OEM tag (no Domain Pack match)?** Gates 1–4 and 6 still enforce JSON schema, `line_id` existence, and uncertainty guards, emitting `validation.status = "PASSED_MODEL_ONLY"` with `unmapped_tags` populated.

---

### Stage 8 — Final Output Report & Continuous Data Feedback

- **Components:**
  - [`ValidatedDiagnosticReport.to_dict()`](../autolog/diagnostics/event_schema.py) / [`autolog/inference/cli.py`](../autolog/inference/cli.py)
  - [`autolog/data/adb_collector.py`](../autolog/data/adb_collector.py) (optional dataset feedback loop)
- **Final Emitted Output (`JSON`):**

```json
{
  "schema_version": "1.0",
  "platform_profile": "android_automotive",
  "software_version": "HU_5.2.1",
  "use_case": "BLUETOOTH_DEVICE_PAIRING",
  "status": "FAILED",
  "failure_stage": "PAIRING",
  "error_code": "PAIRING_TIMEOUT",
  "evidence": [
    {
      "line_id": 103,
      "supports": "BT_PAIRING_STARTED"
    },
    {
      "line_id": 104,
      "supports": "BT_PAIRING_FAILED"
    }
  ],
  "explanation": "Discovery succeeded and pairing started for <MAC_1>, followed by a pairing timeout after 15 seconds.",
  "root_cause_hypothesis": "Remote device did not complete bonding before the timeout window.",
  "unknowns": [
    "Remote device logs are not visible from head-unit Logcat."
  ],
  "validation": {
    "status": "PASSED",
    "authoritative_source": "hybrid",
    "issues": [],
    "unmapped_tags": []
  },
  "confidence": null
}
```

#### How Live Captures Loop Back Into Training Data
When running [`autolog/data/adb_collector.py`](../autolog/data/adb_collector.py) on a phone, emulator, or AAOS bench:
1. Live ADB logs pass through Stages 1–4 + Stage 7 (`scan_for_pii()` asserts 0 leaks).
2. `select_diagnostic_window_lines()` prunes 500–1,000 noisy raw Logcat lines down to a compact ~40-line window preserving every evidence `line_id`, ±2 surrounding context lines, and `E`/`F` lines.
3. `deduplicate_samples()` removes exact SHA-256 duplicates, and `group_aware_split()` splits strictly by `session_id` into leak-free `train.jsonl`, `val.jsonl`, and `test.jsonl`.
4. Those JSONL files feed directly into [`tokenizer/train_tokenizer.py`](../tokenizer/train_tokenizer.py), [`autolog/training/pretrain.py`](../autolog/training/pretrain.py), [`autolog/instruction/sft_train.py`](../autolog/instruction/sft_train.py), and [`evaluation/benchmark.py`](../evaluation/benchmark.py).

---

## 3. At-a-Glance Transformation Summary

| Stage | Component | Input Form | Output Form | Core Transformation |
| --- | --- | --- | --- | --- |
| **0** | `cli.py` / `adb_collector.py` | Log file or live `adb logcat` | `List[str]` | Capture raw Android log lines + SDK/build metadata |
| **1** | `log_parser.py` | `Iterable[str]` | `List[LogRecord]` | Parse fields, assign immutable `line_id`s, normalize relative `timestamp_ms` |
| **2** | `sanitizer.py` | `List[LogRecord]` | Sanitized `List[LogRecord]` | Session-consistent PII pseudonymization (`<MAC_1>`, `<SSID_1>`) + `<SECRET>` stripping |
| **3** | `pack_loader.py` + `event_normalizer.py` | Sanitized `LogRecord`s + YAML packs | `NormalizationOutput` | Match layered rules (`android-core` + platform + OEM) → canonical `NormalizedEvent`s + correlation keys |
| **4** | `usecase_engine.py` | `Tuple[NormalizedEvent, ...]` | `List[JourneyResult]` | Correlate concurrent entities, apply negative guards, evaluate terminal states & stage-gated timeouts |
| **5** | `dataset_builder.py` + `tokenizer_utils.py` | `DiagnosticSample` | Prompt `str` → `Tensor [1, T]` | Format special-token prompt and encode via 32K Byte-Level BPE (`-100` prompt masking in SFT) |
| **6** | `model.py` (`AutoLogR1`) + `generate.py` | `Tensor [1, T]` | Raw JSON `str` | Decoder-only Transformer (RoPE, SwiGLU, RMSNorm, causal SDPA) autoregressive JSON decoding |
| **7** | `evidence_validator.py` | Raw JSON + logs + events + journeys | `ValidatedDiagnosticReport` | Enforce 6 deterministic gates (JSON, taxonomy, `line_id` existence, grounding, state consistency, uncertainty) |
| **8** | `cli.py` / `adb_collector.py` / `benchmark.py` | `ValidatedDiagnosticReport` | CLI JSON / JSONL splits / Scorecard | Emit verified report, log zero-leak training shards, or compute stratified evaluation metrics |
