# System Architecture

**Status:** Draft v0.1  
**Scope:** Platform-agnostic Android log diagnostics architecture (smartphones, tablets, Android Automotive OS / infotainment head units, and embedded Android devices)  
**Core objective:** Combine deterministic log/state processing with a **small, specialized language model** to identify user/system **use cases**, detect **failures**, pinpoint **failure stages**, and produce **evidence-backed diagnostic reports**.

---

## 1. Architectural Vision

Android systems across form factors—whether a consumer smartphone, a vehicle infotainment head unit (AAOS), or an embedded Android device—share the same foundational logging, service, and binder/HAL architecture, while differing in hardware peripherals, OEM services, and domain-specific use cases.

This architecture is designed around three core ideas:

1. **Adaptable to any Android system:** A shared Android core pipeline handles log parsing, privacy redaction, correlation, model inference, and evidence validation. Form-factor and OEM specifics (phone telephony/camera/apps vs. automotive DCSM/CarPlay/Vehicle HAL) are isolated into **pluggable Platform & Domain Packs**.
2. **Small, focused model:** Rather than relying on a massive general-purpose LLM, the system trains a compact decoder-only Transformer (starting with a ~50M validation model and scaling only as needed for target accuracy and deployment budget) specialized in reading raw and normalized Android logs to recognize use cases and failures.
3. **Hybrid truth model (Deterministic + ML):** Deterministic software remains the source of truth for event normalization, authoritative component state, and evidence verification. The small model handles noisy, unfamiliar, or cross-component log sequences, journey interpretation, and qualified failure hypotheses—never overriding verified system state.

---

## 2. High-Level System Overview

```mermaid
flowchart TD
    subgraph Sources ["1. Android Target Sources (Pluggable)"]
        S1["Android Phone / Tablet<br/>(Logcat, Bugreport, Callbacks)"]
        S2["Android Automotive / Infotainment HU<br/>(Logcat, DCSM, VHAL, Projection)"]
        S3["Lab / CI / Test Bench<br/>(ADB Stream, Saved Log Files)"]
    end

    subgraph Profiles ["Platform & Domain Packs (Config / Plugins)"]
        P1["android-core<br/>(Activity, Power, Crash/ANR, Binder)"]
        P2["android-phone<br/>(Modem, Camera, Biometrics, Wi-Fi, BT)"]
        P3["android-automotive<br/>(DCSM, HFP/A2DP, USB, AA/CarPlay, Audio)"]
        P4["oem-adapter<br/>(Vendor Tags & Custom Services)"]
    end

    subgraph Pipeline ["2. Core Platform-Agnostic Pipeline"]
        A["Authorized Collection Adapter"]
        B["Privacy Redaction & Log Preprocessor<br/>(Parse, Normalize Time, Assign Line IDs, Window)"]
        C["Pluggable Event Normalizer"]
        D["Journey Correlation & Deterministic State Engine"]
        E["Small Diagnostic Model<br/>(Use-Case & Failure Recognition)"]
        F["Evidence & Schema Validator"]
        G["Structured Diagnostic Report (JSON)"]
    end

    subgraph Outputs ["3. Consumption & Feedback Loop"]
        O1["Local CLI / Developer Triage"]
        O2["Offline Queue -> Backend Fleet / CI Analytics"]
        O3["Engineer Review & Correction"]
        O4["Curated Training & Eval Dataset"]
    end

    S1 --> A
    S2 --> A
    S3 --> A

    A --> B
    B --> C
    B --> E
    Profiles -.-> C
    Profiles -.-> D
    C --> D
    C --> E
    D --> F
    E --> F
    F --> G

    G --> O1
    G --> O2
    O2 --> O3
    O1 --> O3
    O3 --> O4
    O4 -.->|"Retrain / Fine-tune"| E
```

---

## 3. Core Architectural Principles

| Principle | Description |
| --- | --- |
| **Platform adaptability via packs, not forks** | Phone, automotive, and OEM differences live in versioned configuration/adapter modules (event vocabularies, parsers, use-case state machines), keeping the core engine and model interface unchanged. |
| **Hybrid authority** | Authoritative Android state machines and deterministic validators govern facts; the small model provides sequence understanding, use-case classification, and diagnostic reasoning over messy logs. |
| **Evidence-first outputs** | Every claimed event, use case, and failure must cite exact `line_id` references from the input window. Unverifiable claims are rejected or downgraded. |
| **Explicit uncertainty** | Missing success signals do not automatically imply failure, and logs rarely prove root cause beyond observed symptoms. The system must distinguish observed facts from hypotheses and output `UNKNOWN` when evidence is insufficient. |
| **Small-model efficiency** | Architecture, tokenization, and context windowing are sized so the model is practical to train, iterate on, and run on developer workstations, CI servers, backends, or resource-bounded devices. |
| **Privacy & authorization by default** | Collection uses only authorized interfaces (ADB/test harness, bugreports, or OEM-approved system integration). PII and secrets are redacted before storage, upload, or model training. |

---

## 4. Layer-by-Layer Architecture

### 4.1 Layer 1: Collection Abstraction Layer

The ingestion layer abstracts away how logs are captured from different Android environments so downstream components receive a uniform record stream.

Supported ingestion modes:

- **Offline / File Mode (Universal):** Standard Android `logcat` dumps (`threadtime`, `brief`, `time`), Android `bugreport` archives, `dropbox` crash/ANR entries, and kernel `dmesg` logs from any phone or HU.
- **Live Developer / Test-Lab Mode:** Streaming over `adb logcat` paired with test-runner markers (UI Automator, Espresso, instrumentation hooks, or bench triggers).
- **On-Device Authorized System Mode:** System-privileged daemon or OEM-integrated collector subscribing to approved log buffers and system callbacks (e.g., Bluetooth/Wi-Fi/USB/Telephony callbacks on phones, or DCSM/CarService/Projection callbacks on AAOS).

> **User-intent boundary:** Raw Logcat entries generally reflect *system activity*, not necessarily *user intent* (for example, Bluetooth discovery or Wi-Fi scanning may be triggered automatically in the background). User-initiated attribution requires explicit UI/input instrumentation or unambiguous contextual evidence.

---

### 4.2 Layer 2: Privacy Redaction & Preprocessing

Transforms raw heterogeneous logs into clean, bounded, traceable sequences.

Responsibilities:

1. **Structured parsing:** Extract timestamp, PID, TID, log level (`V/D/I/W/E/F`), tag, process/component, and message body.
2. **Line-ID assignment:** Attach stable monotonic `line_id` values to every retained log line so downstream reports can cite exact evidence.
3. **Timestamp normalization:** Standardize timestamps while preserving exact ordering and inter-event time deltas (crucial for detecting timeouts and stalls).
4. **PII & secret redaction:** Consistently pseudonymize or strip sensitive fields across both mobile and automotive environments:
   - Phone numbers, IMEI/IMSI, ICCID, MAC addresses, IP addresses, Wi-Fi SSIDs, Bluetooth device names
   - User emails, account IDs, GPS coordinates, auth tokens, API keys, cookies
   - Vehicle Identification Numbers (VINs), license plates, and fleet identifiers (automotive)
5. **Noise control & deduplication:** Collapse burst spam and repeated identical keep-alive lines while preserving repetition counts and boundary timestamps.
6. **Metadata tagging:** Attach `platform_profile` (`android_phone`, `android_automotive`, etc.), Android API level, build/software version, and session ID.
7. **Windowing & session segmentation:** Group logs into bounded diagnostic windows (initially 10–30 second windows or session-bounded slices) so long journeys are segmented cleanly rather than blindly truncated.

---

### 4.3 Layer 3: Pluggable Platform & Domain Packs (Event Normalization)

To remain adaptable across any Android product, domain knowledge is packaged into modular **Domain Packs**. Each pack defines:

- **Parser & tag patterns:** Rules mapping raw log lines or callbacks to canonical events.
- **Normalized event vocabulary:** Versioned event identifiers independent of OEM phrasing.
- **Use-case definitions & state transitions:** Expected stages, allowed order variations, timeout thresholds, and explicit failure codes.
- **Evaluation fixtures:** Success, failure, incomplete, ambiguous, and negative test cases.

#### Pack Composition Model

```text
Active Runtime Profile = android-core + <form-factor pack> + [optional oem-adapter]
```

| Pack | Target Systems | Example Covered Domains |
| --- | --- | --- |
| `android-core` | All Android devices | App launch/crash/ANR, Activity/Service lifecycle, Binder/IPC, Boot & Power/Doze, Permissions, AudioFocus, Storage |
| `android-phone` | Smartphones & tablets | Cellular/Modem & calls, Wi-Fi/5G handoff, Bluetooth wearables/audio, Camera, Biometrics, NFC, Notifications, Battery |
| `android-automotive` | AAOS / Infotainment HUs | DCSM, Bluetooth pairing/HFP/A2DP, USB enumeration, Android Auto & CarPlay projection, CarService/VHAL, Multi-zone Audio |
| `oem-adapter` | Specific vendor builds | Proprietary log tags, custom HAL messages, vendor-specific error codes |

#### Example Cross-Platform Event Normalization

| Platform Context | Raw Log Evidence (Illustrative) | Normalized Event |
| --- | --- | --- |
| Android Core | `ActivityTaskManager: Displayed com.example/.MainActivity` | `APP_LAUNCH_COMPLETED` |
| Android Core | `AndroidRuntime: FATAL EXCEPTION: main` | `APP_CRASH_FATAL` |
| Android Phone | `WifiClientModeImpl: AssocRejectEvent status=17` | `WIFI_ASSOCIATION_FAILED` |
| Android Phone | `CameraService: connectHelper: Could not open camera` | `CAMERA_OPEN_FAILED` |
| Android Automotive | `BluetoothBondStateMachine: Bond timeout` | `BT_PAIRING_FAILED` |
| Android Automotive | `ProjectionManager: Session active` | `PROJECTION_SESSION_STARTED` |

Each normalized event preserves its `source_line_ids`, `timestamp_ms`, `component`, `authority` (`callback` vs. `parsed_log`), and `schema_version`.

---

### 4.4 Layer 4: Deterministic Journey Correlation & State Engine

The deterministic engine tracks structured journeys across concurrent Android subsystems.

Responsibilities:

- Correlate related events using session IDs, PID/UID, device addresses, or temporal proximity.
- Track multiple concurrent journeys (e.g., an incoming phone call interrupting media playback or navigation).
- Handle duplicate, out-of-order, and late-arriving log lines.
- Evaluate explicit success signals, explicit failure signals, and documented timeout rules.
- Maintain authoritative component state snapshots to cross-check model predictions.

**Key rule:** The engine never declares `FAILED` solely because a success log is missing; it marks the journey `IN_PROGRESS` or `UNKNOWN` unless an explicit error or configured timeout rule triggers.

---

### 4.5 Layer 5: Small Diagnostic Language Model

The small model is the adaptive intelligence layer that complements deterministic rules—especially when logs are noisy, truncated, cross-component, or come from an unseen Android version or OEM build.

#### Inputs
The model accepts a structured prompt combining:
- Target metadata (`platform_profile`, Android/software version)
- Raw preprocessed log lines with `line_id` prefixes
- Normalized events produced by the active Domain Packs (when available)

Training on **raw logs**, **normalized events**, and **mixed raw + normalized** inputs enables the model to:
- Generalize to unfamiliar OEM log formats (via raw logs)
- Reason cleanly over multi-step journeys (via normalized events)
- Map new raw evidence to known failure semantics (via mixed inputs)

#### Core Responsibilities
1. **Use-case identification:** Recognize which user or system journey occurred (e.g., `APP_COLD_START`, `WIFI_CONNECT`, `BLUETOOTH_DEVICE_PAIRING`, `PROJECTION_START`).
2. **Outcome classification:** Classify the journey as `SUCCESS`, `FAILED`, `IN_PROGRESS`, or `UNKNOWN`.
3. **Failure localization:** Identify the failure stage and error category when `status == FAILED`.
4. **Evidence citation:** Return exact `line_id` values supporting the conclusion.
5. **Qualified explanation:** Summarize observed progression, propose a bounded hypothesis when appropriate, and list explicit `unknowns` that the logs do not prove.

#### Model Sizing Philosophy
- **Architecture:** Decoder-only Transformer with RoPE, SwiGLU, RMSNorm, causal self-attention, and a domain-adapted byte-level BPE tokenizer (32K vocab) with structured special tokens (`<|log|>`, `<|event|>`, `<|evidence|>`, `<|diagnosis|>`, `<|json_start|>`, `<|json_end|>`).
- **Right-sized progression:** Validate the complete stack first with a **~50M parameter** model (fast local iteration on a single 12GB GPU), then evaluate intermediate scales (**100M–300M**) up to a **~1.5B** ceiling depending on benchmark accuracy vs. latency/memory targets.

---

### 4.6 Layer 6: Evidence & Schema Validator

A deterministic gatekeeper sits between the small model and every downstream consumer.

The validator verifies every model output and **rejects or downgrades** it if any check fails:

1. **Schema compliance:** Output must parse as valid JSON matching the versioned diagnostic contract.
2. **Line-ID existence:** Every cited `line_id` must exist in the input log window.
3. **Event grounding:** Cited lines must correspond to actual input content; invented log events are blocked.
4. **State consistency:** Model conclusions must not contradict authoritative deterministic state (e.g., claiming `SUCCESS` when an authoritative fatal crash or disconnect callback occurred).
5. **Vocabulary validity:** `use_case`, `status`, `failure_stage`, and `error_code` must belong to the active profile's taxonomy (or be explicitly marked `UNKNOWN`).
6. **Overclaim guard:** Root-cause statements must remain framed as hypotheses unless backed by definitive evidence.

When validation fails, the system falls back to the deterministic engine's partial result (or marks the verdict `UNKNOWN` with a validation flag) rather than emitting unverified output.

---

### 4.7 Canonical Diagnostic Output Contract

All Android targets emit a unified, schema-versioned JSON report:

```json
{
  "schema_version": "1.0",
  "platform_profile": "android_phone",
  "software_version": "Android_15_Build_X",
  "use_case": "WIFI_NETWORK_CONNECT",
  "status": "FAILED",
  "failure_stage": "ASSOCIATION",
  "error_code": "WIFI_ASSOC_REJECTED",
  "evidence": [
    {
      "line_id": 204,
      "supports": "WIFI_CONNECT_REQUESTED"
    },
    {
      "line_id": 211,
      "supports": "WIFI_ASSOCIATION_FAILED"
    }
  ],
  "explanation": "Wi-Fi connection was requested, but association was rejected with status 17.",
  "root_cause_hypothesis": "Access point rejected association, possibly due to load or incompatible security parameters.",
  "unknowns": [
    "Logs do not include access-point side rejection details."
  ],
  "validation": {
    "status": "PASSED",
    "authoritative_source": "hybrid"
  },
  "confidence": null
}
```

*(The exact same contract applies to `platform_profile: "android_automotive"` for scenarios such as `BLUETOOTH_DEVICE_PAIRING`, `USB_ENUMERATION`, or `ANDROID_AUTO_PROJECTION`.)*

---

## 5. Deployment Topologies

Because the core pipeline and small model are decoupled from transport and storage, the same architecture supports three deployment modes:

| Topology | Primary Users | Execution Layout |
| --- | --- | --- |
| **1. Local CLI / Workstation** | Android engineers, QA, triage | Feed `logcat` / `bugreport` files locally → preprocessor + domain pack + small quantized model → JSON/HTML report. Zero cloud dependency. |
| **2. CI / Test-Lab Pipeline** | Automated device farms (phones & HU benches) | Capture logs per test case → batch/API inference service → automatic failure clustering, regression diffs across builds. |
| **3. Field Hybrid (Device + Backend)** | Fleet vehicles (AAOS) or opt-in mobile diagnostics | On-device authorized collector performs redaction, event normalization, and deterministic state tracking, buffers compact bundles in a local durable queue (e.g., SQLite), and uploads securely to backend inference & fleet analytics (optional on-device quantized inference if hardware budget permits). |

### Backend API Surface (When Server-Side Enabled)

```text
POST /api/v1/analyze              # Stateless log-window analysis (CLI / CI)
POST /api/v1/events/batch         # Batched normalized events from devices
POST /api/v1/journeys             # Correlated journey summaries
POST /api/v1/diagnostics          # Persisted diagnostic reports
POST /api/v1/diagnostics/feedback # Engineer-verified corrections for training
```

---

## 6. Continuous Improvement & Feedback Loop

1. **Triage & review:** Engineers inspect diagnostic reports in CLI, CI, or fleet dashboards and correct misclassified use cases, failure stages, or false positives.
2. **Curated ingestion:** Verified corrections are sanitized, deduplicated, tagged with `platform_profile` and `software_version`, and added to versioned datasets.
3. **Leak-free evaluation:** Datasets are split by device/session/software version, with dedicated held-out sets for unseen Android versions and unseen OEM tags.
4. **Iterative retraining:** Curated examples feed supervised fine-tuning (SFT) and later verifiable-reward optimization, gated by strict metrics:
   - False-positive failure rate
   - Failure detection recall
   - Use-case & failure-stage accuracy
   - Evidence precision & recall
   - JSON schema validity & `UNKNOWN` abstention accuracy

---

## 7. Non-Goals & Guardrails

- **No silent autonomous remediation:** The system diagnoses; it does not mutate Android system settings, phone state, or vehicle/HU configuration.
- **No continuous raw log exfiltration:** Field deployments upload filtered diagnostic bundles under policy controls, not unfiltered raw Logcat firehoses.
- **No model-only ground truth:** The small model never replaces authoritative Android framework, HAL, or OEM state machines.
- **No premature scaling:** The pipeline, domain packs, and evaluation suite must be proven with a small model (~50M) before investing in larger training runs.

---

## 8. Documentation Suite

This architecture document is the entry point for the `docs/` directory. Detailed specifications live in the companion documents:

1. [system-architecture.md](./system-architecture.md) *(this document)* — End-to-end adaptable Android architecture.
2. [data-and-tokenization.md](./data-and-tokenization.md) — Logcat parsing, PII redaction, dataset schema, negative examples, and BPE tokenizer design.
3. [domain-packs.md](./domain-packs.md) — Schema and authoring guide for `android-core`, `android-phone`, `android-automotive`, and `oem-adapter` packs.
4. [model-and-training.md](./model-and-training.md) — Small Transformer architecture (50M → target scale), pretraining, SFT, and verifiable-reward training.
5. [evaluation-and-validation.md](./evaluation-and-validation.md) — Deterministic evidence validator rules and diagnostic benchmark metrics.
