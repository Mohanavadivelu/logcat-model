# Evaluation & Validation Strategy

**Status:** Draft v0.1  
**Parent document:** [system-architecture.md](./system-architecture.md)  
**Related:** [data-and-tokenization.md](./data-and-tokenization.md), [domain-packs.md](./domain-packs.md), [model-and-training.md](./model-and-training.md)  
**Scope:** Runtime deterministic Evidence & Schema Validator, confidence calibration, offline benchmark metrics, cross-platform test suites, and release gates.

---

## 1. Core Principle: Perplexity Is Not Diagnostic Quality

A small language model can achieve low next-token perplexity while still fabricating `line_id`s, mistaking background activity for user failures, or overclaiming root causes.

This system therefore enforces quality at **two distinct layers**:

1. **Runtime Guardrail (Deterministic Evidence & Schema Validator):** Runs on *every* inference response before any report is emitted to a user, CI pipeline, or fleet backend.
2. **Offline Evaluation Suite:** Measures end-to-end diagnostic accuracy across Android phones, infotainment head units (AAOS), negative confounders, and out-of-distribution (OOD) builds before any model checkpoint or Domain Pack is promoted.

---

## 2. Runtime Evidence & Schema Validator

The validator is a deterministic module (`autolog/diagnostics/evidence_validator.py`) that audits every candidate JSON output produced by the small model against both the raw input window and the Deterministic Journey Engine.

### 2.1 Six-Gate Validation Pipeline

```mermaid
flowchart TD
    M["Raw Model Output"] --> G1["Gate 1: Delimiter & JSON Parse<br/>(&lt;|json_start|&gt; ... &lt;|json_end|&gt;)"]
    G1 --> G2["Gate 2: Versioned Schema & Taxonomy Check"]
    G2 --> G3["Gate 3: Exact line_id Existence Check"]
    G3 --> G4["Gate 4: Evidence Grounding Check"]
    G4 --> G5["Gate 5: Authoritative State Consistency Check"]
    G5 --> G6["Gate 6: Root-Cause & Confidence Guard"]
    G6 --> PASS["Emit Report (validation.status = PASSED)"]

    G1 -.->|Fail| FB["Fallback / Downgrade Policy"]
    G2 -.->|Fail| FB
    G3 -.->|Fail| FB
    G4 -.->|Fail| FB
    G5 -.->|Fail| FB
    G6 -.->|Fail| FB
```

| Gate | Rule Checked | Example Caught Defect |
| --- | --- | --- |
| **1. JSON Extraction** | Response contains valid JSON between `<\|json_start\|>` and `<\|json_end\|>` with no trailing corruption. | Truncated JSON or prose outside delimiters. |
| **2. Schema & Taxonomy** | All required fields exist; `status` ∈ `{SUCCESS, FAILED, IN_PROGRESS, UNKNOWN}`; `use_case`, `failure_stage`, and `error_code` are valid for the active Domain Pack (or `UNKNOWN`). | Invented status `"PARTIAL_OK"` or unknown error code. |
| **3. `line_id` Existence** | Every `evidence[].line_id` exists in the input log window. | Model cites `line_id: 199` when window only has lines `101–120`. |
| **4. Evidence Grounding** | Cited lines actually support the claimed event/failure (cross-checked against normalized events when available; non-empty evidence required for `SUCCESS`/`FAILED`). | Model cites a harmless info line as `BT_PAIRING_FAILED`. |
| **5. State Consistency** | Model `status` and `failure_stage` do not contradict authoritative deterministic state (e.g., explicit callback or fatal crash). | Model outputs `SUCCESS` when `APP_CRASH_FATAL` occurred in the same correlated journey. |
| **6. Overclaim & Confidence Guard** | `confidence` must be `null` unless produced by a registered calibrator; `unknowns` must be present when root cause is not directly logged. | Arbitrary model-generated `"confidence": 0.99` or unsupported hardware fault claim. |

### 2.2 Failure & Downgrade Policy

When any gate fails, the validator **never silently passes unverified claims**:

| Failure Mode | Validator Action | Emitted `validation.status` |
| --- | --- | --- |
| Valid JSON + all gates pass (Domain Pack matched) | Emit full report | `PASSED` (`authoritative_source: "hybrid"`) |
| Valid JSON + Gates 1–4, 6 pass, but no Domain Pack rule matched | Emit report with `unmapped_tags` metadata | `PASSED_MODEL_ONLY` (`authoritative_source: "model_only"`) |
| Gate 5 fails (contradicts authoritative deterministic state) | Override with deterministic engine state & evidence; flag model disagreement | `DOWNGRADED_TO_DETERMINISTIC` |
| Gate 3 or 4 fails (hallucinated `line_id` or ungrounded claim) | Strip unverified claims; fall back to deterministic result if available, else `UNKNOWN` | `DOWNGRADED_TO_UNKNOWN` |
| Gate 1 or 2 fails (malformed JSON / invalid schema) | Fall back to deterministic summary if available, else emit structured `UNKNOWN` error envelope | `REJECTED_SCHEMA` |

---

## 3. Confidence Calibration

- **Ground-truth rule:** Training labels never contain invented confidence scores (`"confidence": null`).
- **Calibrated estimation (optional post-v0.1):** When confidence scores are needed for fleet triage prioritization, compute them post-hoc using a separate calibrator (`autolog/diagnostics/confidence_calibration.py`) trained on held-out validation splits using:
  - Token-level log-probabilities on key verdict fields (`use_case`, `status`, `failure_stage`)
  - Agreement/disagreement features with the Deterministic Journey Engine
  - Temperature scaling or isotonic regression
- **Calibration quality metrics:** Expected Calibration Error (**ECE**) and **Brier score** evaluated on both in-distribution and OOD test sets.

---

## 4. Offline Evaluation Metrics

### 4.1 Primary Production Metrics (Release-Blocking)

| Metric | Definition | Why It Matters |
| --- | --- | --- |
| **False-Positive Failure Rate (FPR)** | Fraction of `SUCCESS`, `IN_PROGRESS`, or negative/confounder journeys incorrectly flagged as `FAILED`. | High FPR causes alert fatigue in CI and fleet analytics. |
| **Failure Detection Recall** | Fraction of true `FAILED` journeys correctly detected as `FAILED`. | Missed failures defeat the core diagnostic purpose. |
| **Evidence Precision** | Fraction of model-cited `line_id`s that exist in input and genuinely support the claim. | Prevents hallucinated citations and builds engineer trust. |
| **Abstention Accuracy** | Accuracy on ambiguous/truncated traces requiring `status == UNKNOWN`. | Ensures honesty when logs lack sufficient evidence. |
| **JSON & Schema Validity** | Fraction of raw model outputs passing Gates 1 & 2 on the first try. | Required for reliable backend/CLI automation. |

### 4.2 Diagnostic & Language-Modeling Metrics

| Metric | Purpose |
| --- | --- |
| **Use-Case Accuracy (Macro F1)** | Correct identification across both common and rare use cases. |
| **Failure-Stage & Error-Code Accuracy** | Pinpointing *where* and *why* a failure occurred (computed over true failures). |
| **Evidence Recall** | Ensuring critical anchor/error lines are not omitted. |
| **Hallucination Rate** | Fraction of outputs citing nonexistent `line_id`s or inventing unlogged events (target: → 0%). |
| **Event Extraction P/R** | Accuracy of normalized event extraction (`T002`) in raw-only mode. |
| **Validation Perplexity** | Tracks pretraining/domain-adaptation convergence only (never a standalone release gate). |

---

## 5. Stratified Benchmark Suites

Every candidate checkpoint is evaluated across five mandatory test slices so regressions on one platform or input mode cannot hide behind high average accuracy:

| Evaluation Slice | Contents | What It Proves |
| --- | --- | --- |
| **1. `android-core` Suite** | App cold starts, fatal crashes, ANRs, timeouts across devices | Core cross-platform Android competence |
| **2. `android-phone` Suite** | Wi-Fi association/auth/DHCP, Bluetooth audio/wearables, mobile lifecycle | Smartphone & tablet adaptability |
| **3. `android-automotive` Suite** | DCSM + Bluetooth discovery/pairing/HFP/A2DP, USB, projection | Infotainment head-unit competence |
| **4. Negative & Confounder Suite** | Background auto-reconnects, periodic scans, user cancellations, truncated `IN_PROGRESS` windows | Resistance to false-positive failure alerts |
| **5. Out-of-Distribution (OOD) Suite** | Unseen Android API levels / software builds, unseen OEM log tags, and **raw-only** input ablation (no normalized events provided) | True generalization beyond training templates |

### Mandatory Ablation Checks
- **Hybrid vs. Deterministic-Only:** Prove the small model adds measurable recall on noisy/unseen-OEM traces over deterministic regexes alone.
- **Mixed vs. Raw-Only Input:** Measure how gracefully the model degrades when Domain Pack rules do not cover an unseen vendor tag.
- **Full Precision vs. Quantized Export:** Verify INT8/INT4 quantized models stay within strict tolerance of the BF16 checkpoint across all five slices.

---

## 6. Evaluation Harness & Report Format

Each evaluation run (`evaluation/` scripts) outputs a machine-readable JSON summary plus a concise markdown scorecard stored alongside the checkpoint:

```json
{
  "checkpoint": "autolog-r1-50m-instruct-v0.1",
  "eval_dataset_version": "1.0",
  "slices": {
    "android_core": {"use_case_f1": 0.0, "failure_recall": 0.0, "fpr": 0.0, "evidence_precision": 0.0},
    "android_phone": {"use_case_f1": 0.0, "failure_recall": 0.0, "fpr": 0.0, "evidence_precision": 0.0},
    "android_automotive": {"use_case_f1": 0.0, "failure_recall": 0.0, "fpr": 0.0, "evidence_precision": 0.0},
    "negative_confounders": {"fpr": 0.0, "abstention_accuracy": 0.0},
    "ood_raw_only": {"use_case_f1": 0.0, "failure_recall": 0.0, "hallucination_rate": 0.0}
  },
  "validator_stats": {
    "passed_hybrid": 0,
    "passed_model_only": 0,
    "downgraded_to_deterministic": 0,
    "downgraded_to_unknown": 0,
    "rejected_schema": 0
  }
}
```

---

## 7. v0.1 Validation & Evaluation Exit Criteria

- [ ] Evidence & Schema Validator implements all 6 gates with unit tests covering every failure/downgrade path.
- [ ] Held-out evaluation fixtures exist for all 5 slices (`android-core`, `android-phone`, `android-automotive`, negative/confounders, OOD raw-only) with zero session overlap against training sets.
- [ ] Automated evaluation runner produces per-slice JSON scorecards comparing deterministic-only baseline vs. hybrid `50M` model.
- [ ] Hallucinated `line_id` rate after runtime validation is strictly **0%**.
