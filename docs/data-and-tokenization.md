# Data Pipeline & Tokenization Design

**Status:** Draft v0.1  
**Parent document:** [system-architecture.md](./system-architecture.md)  
**Scope:** End-to-end data ingestion, Android Logcat parsing, PII redaction, dataset schemas, splitting rules, and 32K byte-level BPE tokenizer design for any Android system (smartphones, tablets, Android Automotive OS / infotainment, and embedded Android).

---

## 1. Why Data & Tokenization Come First

For a **small language model** (starting at ~50M parameters and scaling modestly), data cleanliness and token efficiency have a larger impact on diagnostic accuracy than raw parameter count:

- Every wasted token on verbose dates, noise spam, or fragmented Android class names shrinks how much of a real user journey fits in context (1K for smoke tests, 4K–8K for production runs).
- Every leaked PII field creates a compliance/security blocker.
- Every near-duplicate session leaking across train/test splits produces misleadingly optimistic accuracy numbers.
- Consistent representation across **Android phones** and **infotainment head units** lets one compact model generalize across form factors.

---

## 2. Supported Android Log Inputs & Canonical Parsed Record

The parser supports standard Android log sources out of the box so the same pipeline works on phone bugreports, ADB test runs, and AAOS head-unit captures:

| Source | Format Examples | Notes |
| --- | --- | --- |
| Android Logcat (`threadtime`) | `03-14 10:15:02.104  1245  1302 I BluetoothAdapter: startDiscovery` | Primary default format (`adb logcat -v threadtime`) |
| Android Logcat (`brief` / `time` / `epoch`) | `I/ActivityManager( 1245): Start proc ...` | Normalized into the same record fields |
| Android `bugreport` / `dropbox` | System, main, radio, events, crash buffers | Preserves source buffer name |
| Kernel `dmesg` | `[  124.502110] usb 1-1: new high-speed USB device` | Useful for USB, power, driver, and modem failures |
| System / OEM Callbacks | Structured JSON event records | Marked with `authority: "callback"` |

### Canonical Parsed Log Record

Every parsed line is normalized into an internal record before redaction and windowing:

```json
{
  "line_id": 103,
  "raw_timestamp": "2026-03-14T10:15:03.000Z",
  "timestamp_ms": 3000,
  "delta_ms": 1000,
  "buffer": "main",
  "pid": 2140,
  "tid": 2188,
  "level": "I",
  "tag": "BluetoothBondStateMachine",
  "message": "Bond state changed: <MAC_1> -> BONDING",
  "repeat_count": 1,
  "authority": "parsed_log"
}
```

Key invariants:
- **`line_id` is immutable** once assigned to a diagnostic window; evidence validation relies on exact `line_id` matching.
- **`timestamp_ms` and `delta_ms`** are stored relative to the start of the window (e.g., `+0ms`, `+1000ms`, `+15000ms`) so the model can recognize timeouts and stalls directly without burning tokens on repeated calendar dates.

---

## 3. Preprocessing Pipeline

```mermaid
flowchart LR
    A["Raw Log Stream / File"] --> B["Format Parser<br/>(threadtime / brief / dmesg)"]
    B --> C["Session-Consistent<br/>PII & Secret Redaction"]
    C --> D["Noise Folding &<br/>Burst Deduplication"]
    D --> E["Relative Timestamping &<br/>Line-ID Assignment"]
    E --> F["Session / Time<br/>Window Segmentation"]
    F --> G["Clean Diagnostic Windows<br/>(JSONL)"]
```

### 3.1 Timestamp Normalization
- Preserve exact chronological ordering across buffers.
- Convert wall-clock timestamps to window-relative milliseconds (`[+0ms]`, `[+1250ms]`, `[+15000ms]`) in model prompts while keeping original timestamps in metadata for engineering tracebacks.
- Flag clock jumps (e.g., NTP/NITZ sync on boot) explicitly with a synthetic marker (`CLOCK_ADJUSTED`) rather than letting negative deltas corrupt timeout detection.

### 3.2 Burst Deduplication & Noise Folding
- Collapse consecutive identical `(tag, level, redacted_message)` lines within a short burst threshold (e.g., 1 second) into a single record with `repeat_count > 1` (rendered as `[x14]`), keeping the first `line_id` and recording the spanned line range in metadata.
- Filter known low-value high-frequency spam only via configurable, profile-specific allow/deny rules—never silently drop `E` (Error), `F` (Fatal), crash traces, or domain-pack anchor tags.

### 3.3 Windowing & Session Segmentation
- **Default baseline:** 10–30 second rolling or event-triggered windows, tuned per domain pack.
- **Session-aware boundaries:** Long journeys (such as a multi-minute boot, OTA install, or call session) are segmented along session boundaries or summarized via deterministic state checkpoints rather than blindly truncating the middle or tail.
- **Token-budget protection:** If a window exceeds the model's context budget (1K in v0.1 smoke tests, 4K/8K later), prioritize retaining anchor events, `W/E/F` lines, and boundary lines before trimming low-priority `V/D` chatter.

---

## 4. Privacy, PII & Secret Redaction

Redaction runs **before** any log leaves a device, enters storage, or reaches model training.

### Critical Rule: Consistent Per-Session Pseudonymization
Never replace distinct entities with an identical generic `<REDACTED>` tag when correlation matters. If MAC address `A4:5E:60:11:22:33` starts pairing on line 101 and times out on line 104, while a second device `B8:27:EB:44:55:66` disconnects on line 102, they **must** map to `<MAC_1>` and `<MAC_2>` consistently within that session so the model and state engine can track which device failed.

### Redaction Rules (Cross-Platform Android)

| Category | Applies To | Replacement Pattern | Example |
| --- | --- | --- | --- |
| Bluetooth / Wi-Fi MAC | Phone, AAOS, All | `<MAC_n>` | `A4:5E:60:11:22:33` → `<MAC_1>` |
| Phone Numbers / MSISDN | Phone, AAOS (HFP) | `<PHONE_n>` | `+1-555-019-2834` → `<PHONE_1>` |
| IMEI / IMSI / ICCID | Phone, Cellular HU | `<DEVICE_ID_n>` | `356938035643809` → `<DEVICE_ID_1>` |
| VIN / License Plate | AAOS / Automotive | `<VIN_n>` | `1HGCM82633A004352` → `<VIN_1>` |
| Wi-Fi SSID / BSSID | Phone, AAOS | `<SSID_n>`, `<BSSID_n>` | `"HomeWifi_5G"` → `"<SSID_1>"` |
| Bluetooth Device Name | Phone, AAOS | `<BT_NAME_n>` | `"Alex's Pixel"` → `"<BT_NAME_1>"` |
| IPv4 / IPv6 Addresses | All | `<IP_n>` | `192.168.1.42` → `<IP_1>` (preserve loopback `127.0.0.1`) |
| Email / Account IDs | Phone, AAOS | `<EMAIL_n>` | `user@example.com` → `<EMAIL_1>` |
| GPS Coordinates | Phone, AAOS | `<GPS_n>` | `37.4220,-122.0841` → `<GPS_1>` |
| Tokens / Keys / Passwords | All | `<SECRET>` | `Bearer eyJ...`, `api_key=...` → `<SECRET>` |

Every redaction run is verified by an automated secret/PII scanner test before data is promoted from `data/interim/` to `data/processed/`.

---

## 5. Corpus Strategy & Training Data Design

### 5.1 Pretraining Corpus Mix (Initial Hypothesis)
To build a compact model that understands Android internals, stack traces, and real device logs without memorizing a single OEM:

| Category | Target Share | Purpose |
| --- | --- | --- |
| Android / AOSP / Linux docs & source | 25% | Framework lifecycle, Binder, HALs, drivers, services |
| Real sanitized Android logs (Phone + AAOS) | 20% | Authentic execution patterns, timing, and noise |
| General technical language & troubleshooting | 15% | Concise diagnostic phrasing and reasoning |
| Java / Kotlin / C / C++ & build/config files | 15% | Call-flow, exception, and stack-trace comprehension |
| Domain-specific docs (BT, Wi-Fi, USB, DCSM, CarPlay/AA) | 15% | Subsystem protocol and state-machine behavior |
| Diagnostic reports, bug reports & issue summaries | 10% | Symptom → evidence → hypothesis structure |

*Adjust this mix empirically using held-out diagnostic evaluations. Review licenses and provenance for every external corpus before ingestion.*

### 5.2 Diagnostic SFT Archetypes (Mandatory Balance)
Every use-case family (whether `WIFI_CONNECT` on a phone or `BLUETOOTH_DEVICE_PAIRING` on a head unit) must include **five** balanced scenario archetypes:

1. **Successful execution (`SUCCESS`)** — Complete happy path with explicit completion evidence.
2. **Explicit failure (`FAILED`)** — Clear failure signal or documented timeout with exact failing stage.
3. **Incomplete execution (`IN_PROGRESS`)** — Journey started, window ended before completion or timeout; must *not* be misclassified as failed.
4. **Ambiguous / truncated evidence (`UNKNOWN`)** — Corrupted, missing anchor lines, or conflicting logs; teaches calibrated abstention.
5. **Negative / confounder examples** — Similar subsystem logs that do **not** represent the target user journey (e.g., background Bluetooth auto-reconnect vs. manual user pairing, or periodic Wi-Fi background scan vs. user-initiated connect).

### 5.3 Three Input Modalities (For Cross-OEM Portability)
Training samples are generated across three input views so the model works both with and without complete Domain Pack coverage:

1. **Raw-only logs:** Teaches reading unfamiliar vendor tags and unseen Android versions.
2. **Normalized-only events:** Teaches clean multi-step journey and state reasoning.
3. **Mixed (raw logs + normalized events):** Primary production mode—teaches grounding normalized semantics back to exact raw `line_id` evidence.

---

## 6. Canonical Dataset Schemas (JSONL)

All processed datasets are stored as line-delimited JSON (`.jsonl`) with mandatory provenance metadata.

### 6.1 Diagnostic SFT Sample Schema

#### Example A — Android Phone (`android_phone`)
```json
{
  "sample_id": "PHONE_WIFI_000042",
  "schema_version": "1.0",
  "platform_profile": "android_phone",
  "android_api": 35,
  "software_version": "AP3A.241005.015",
  "domain": "WIFI",
  "input_mode": "mixed",
  "provenance": {
    "source": "lab_device_farm",
    "device_group": "pixel_test_pool_a",
    "session_id": "sess_981204",
    "reviewer": "eng_verified"
  },
  "input_logs": [
    {"line_id": 201, "timestamp_ms": 0, "level": "I", "tag": "WifiService", "message": "connect networkId=4 ssid=<SSID_1>"},
    {"line_id": 204, "timestamp_ms": 320, "level": "I", "tag": "WifiClientModeImpl", "message": "Connecting to <BSSID_1>"},
    {"line_id": 211, "timestamp_ms": 1850, "level": "W", "tag": "WifiClientModeImpl", "message": "AssocRejectEvent bssid=<BSSID_1> status=17"}
  ],
  "normalized_events": [
    {"event": "WIFI_CONNECT_REQUESTED", "timestamp_ms": 0, "source_line_ids": [201]},
    {"event": "WIFI_ASSOCIATION_FAILED", "timestamp_ms": 1850, "source_line_ids": [211]}
  ],
  "expected_output": {
    "use_case": "WIFI_NETWORK_CONNECT",
    "status": "FAILED",
    "failure_stage": "ASSOCIATION",
    "error_code": "WIFI_ASSOC_REJECTED",
    "evidence": [
      {"line_id": 201, "supports": "WIFI_CONNECT_REQUESTED"},
      {"line_id": 211, "supports": "WIFI_ASSOCIATION_FAILED"}
    ],
    "explanation": "Wi-Fi connection to <SSID_1> was initiated, but association was rejected with status 17.",
    "root_cause_hypothesis": "Access point rejected association (status 17 typically indicates AP unable to handle additional stations).",
    "unknowns": [
      "Access-point internal state and client count are not visible in device logs."
    ]
  }
}
```

#### Example B — Android Automotive / Infotainment (`android_automotive`)
```json
{
  "sample_id": "AUTO_BT_000001",
  "schema_version": "1.0",
  "platform_profile": "android_automotive",
  "android_api": 34,
  "software_version": "HU_5.2.1",
  "domain": "BLUETOOTH",
  "input_mode": "mixed",
  "provenance": {
    "source": "hu_bench",
    "device_group": "bench_rig_03",
    "session_id": "sess_441012",
    "reviewer": "eng_verified"
  },
  "input_logs": [
    {"line_id": 101, "timestamp_ms": 0, "level": "I", "tag": "DCSM", "message": "Bluetooth discovery started"},
    {"line_id": 102, "timestamp_ms": 1000, "level": "I", "tag": "Bluetooth", "message": "Device discovered <MAC_1>"},
    {"line_id": 103, "timestamp_ms": 2000, "level": "I", "tag": "Bluetooth", "message": "Pairing initiated <MAC_1>"},
    {"line_id": 104, "timestamp_ms": 17000, "level": "E", "tag": "Bluetooth", "message": "Pairing timeout <MAC_1>"}
  ],
  "normalized_events": [
    {"event": "BT_DISCOVERY_STARTED", "timestamp_ms": 0, "source_line_ids": [101]},
    {"event": "BT_DEVICE_DISCOVERED", "timestamp_ms": 1000, "source_line_ids": [102]},
    {"event": "BT_PAIRING_STARTED", "timestamp_ms": 2000, "source_line_ids": [103]},
    {"event": "BT_PAIRING_FAILED", "timestamp_ms": 17000, "source_line_ids": [104]}
  ],
  "expected_output": {
    "use_case": "BLUETOOTH_DEVICE_PAIRING",
    "status": "FAILED",
    "failure_stage": "PAIRING",
    "error_code": "PAIRING_TIMEOUT",
    "evidence": [
      {"line_id": 103, "supports": "BT_PAIRING_STARTED"},
      {"line_id": 104, "supports": "BT_PAIRING_FAILED"}
    ],
    "explanation": "Discovery succeeded and pairing was initiated for <MAC_1>, followed by a pairing timeout after 15 seconds.",
    "root_cause_hypothesis": "Pairing did not complete within the timeout window.",
    "unknowns": [
      "Logs do not establish whether the remote phone rejected, ignored, or failed to receive the pairing prompt."
    ]
  }
}
```

### 6.2 Prompt & Target Serialization Format
To keep token usage tight and parsing deterministic, diagnostic samples serialize into a strict structured template:

```text
<|bos|><|system|>
Analyze the Android log sequence. Identify the use case, status, failure stage, exact evidence line IDs, and unknowns. Return schema-valid JSON only.
<|user|>
platform=android_automotive api=34 sw=HU_5.2.1
<|log|>L101 <|timestamp|>+0ms I <|component|>DCSM: Bluetooth discovery started
<|log|>L102 <|timestamp|>+1000ms I <|component|>Bluetooth: Device discovered <MAC_1>
<|log|>L103 <|timestamp|>+2000ms I <|component|>Bluetooth: Pairing initiated <MAC_1>
<|log|>L104 <|timestamp|>+17000ms E <|component|>Bluetooth: Pairing timeout <MAC_1>
<|event|>BT_DISCOVERY_STARTED [L101]
<|event|>BT_DEVICE_DISCOVERED [L102]
<|event|>BT_PAIRING_STARTED [L103]
<|event|>BT_PAIRING_FAILED [L104]
<|assistant|><|diagnosis|><|json_start|>
{"use_case":"BLUETOOTH_DEVICE_PAIRING","status":"FAILED","failure_stage":"PAIRING","error_code":"PAIRING_TIMEOUT","evidence":[{"line_id":103,"supports":"BT_PAIRING_STARTED"},{"line_id":104,"supports":"BT_PAIRING_FAILED"}],"explanation":"Discovery succeeded and pairing was initiated for <MAC_1>, followed by a pairing timeout after 15 seconds.","root_cause_hypothesis":"Pairing did not complete within the timeout window.","unknowns":["Logs do not establish whether the remote phone rejected, ignored, or failed to receive the pairing prompt."]}
<|json_end|><|eos|>
```

During **SFT**, cross-entropy loss is masked to **0** for all tokens prior to `<|diagnosis|>` so the model focuses its capacity on generating accurate, schema-valid diagnostics rather than memorizing input prompts.

---

## 7. Deduplication & Leak-Free Splitting

1. **Exact & near-duplicate removal:**
   - Exact deduplication via SHA-256 over canonicalized `(tag, level, redacted_message)` sequences.
   - Near-duplicate filtering (MinHash/Jaccard over message templates) so repeated synthetic or automated bench loops do not dominate the corpus.
2. **Group-aware splits (mandatory):**
   - Never split windows from the same `session_id` or same capture run across `train`, `val`, and `test`.
   - Split by `session_id` / `device_group` / `software_version`.
3. **Dedicated Out-of-Distribution (OOD) test set:**
   - Maintain a permanent held-out OOD split containing **unseen Android/software versions**, **unseen OEM log tags**, and **cross-platform scenarios** (e.g., testing phone Bluetooth logs when most BT samples came from AAOS, and vice versa).

---

## 8. Tokenizer Design (32K Byte-Level BPE)

### 8.1 Choice of Algorithm
Use a **Byte-Level BPE** tokenizer (via Hugging Face `tokenizers`) with an initial **32,000-token vocabulary**:
- **Zero `<|unk|>` failures** on arbitrary punctuation, hex dumps, stack traces, binary-ish vendor logs, or Unicode app names.
- Fits well with a compact embedding table for the 50M starter model (`32,000 × 512 ≈ 16.4M` tied embedding parameters) while scaling cleanly to larger hidden sizes.

### 8.2 Reserved Special Tokens

| Token | Purpose |
| --- | --- |
| `<\|pad\|>` | Batch padding (excluded from attention & loss) |
| `<\|unk\|>` | Fallback reserve token |
| `<\|bos\|>` | Sequence start |
| `<\|eos\|>` | Document / turn / sample boundary |
| `<\|system\|>`, `<\|user\|>`, `<\|assistant\|>` | Instruction role boundaries |
| `<\|log\|>` | Prefix for each raw preprocessed log line |
| `<\|event\|>` | Prefix for each deterministic normalized event |
| `<\|timestamp\|>` | Delimiter before relative timestamp (`+1000ms`) |
| `<\|component\|>` | Delimiter before Android tag/component |
| `<\|evidence\|>` | Reserved marker for inline evidence spans |
| `<\|diagnosis\|>` | Start of model-generated diagnostic output (SFT loss starts here) |
| `<\|json_start\|>`, `<\|json_end\|>` | Deterministic delimiters for JSON extraction |

### 8.3 Technical Vocabulary Evaluation Targets
Rather than hardcoding hundreds of brittle tokens, train BPE on a balanced corpus of Android/AOSP code, real phone + automotive logs, and JSON diagnostics, then inspect fragmentation on core cross-platform identifiers:

- **Android Core:** `ActivityManager`, `ActivityTaskManager`, `AndroidRuntime`, `FATAL EXCEPTION`, `ANR in`, `WindowManager`, `PowerManager`, `AUDIOFOCUS_GAIN`, `SecurityException`, `NullPointerException`, `Binder`
- **Phone / Connectivity:** `WifiClientModeImpl`, `ConnectivityService`, `TelephonyManager`, `CameraService`, `BiometricService`, `BluetoothAdapter`, `BluetoothDevice`, `BOND_BONDED`, `BOND_NONE`, `startDiscovery`, `createBond`
- **Automotive / Infotainment:** `CarService`, `VehicleHal`, `DCSM_DEVICE_CONNECTED`, `USB_DEVICE_ATTACHED`, `CarPlaySession`, `AndroidAuto`, `ProjectionManager`

### 8.4 Sequence Packing
- **Pretraining:** Concatenate tokenized documents separated by `<|eos|>` and slice into fixed-length blocks (`1,024` tokens for v0.1 smoke tests; `4,096` → `8,192` for larger runs) to eliminate padding waste. Ensure cross-document attention masking (or clean `<|eos|>` resets) is tested.
- **SFT:** Pack only if document-boundary attention masks are supported; otherwise pad to dynamic batch max length with loss masked on `<|pad|>` and prompt tokens.

### 8.5 Tokenizer Evaluation Metrics
Before freezing the v0.1 tokenizer, measure on **held-out real phone and automotive logs**:
1. **Average tokens per Logcat line** (target: compact, minimal over-splitting of tags/timestamps).
2. **Average tokens per 15–30s diagnostic window** (must comfortably fit within 1K for starter scenarios and 4K for complex multi-component journeys).
3. **Identifier fragmentation ratio** (tokens per common Android/OEM symbol).
4. **JSON schema overhead** (tokens required for canonical diagnostic output).
5. **Unseen-OEM robustness** (compression on held-out vendor logs never seen during tokenizer training).

---

## 9. v0.1 Data & Tokenizer Exit Criteria

Before moving to the 50M smoke test run:

- [ ] Parser handles `threadtime`, `brief`, and `dmesg` logs with deterministic `line_id` assignment.
- [ ] Session-consistent PII/secret redactor passes unit tests covering phone and automotive identifiers (0 leaked secrets/PII on test suite).
- [ ] Window builder produces JSONL samples validating against the v1.0 schema for both `android_phone` and `android_automotive` fixtures.
- [ ] Deduplication and session/version-aware splitter passes leakage unit tests.
- [ ] 32K Byte-Level BPE tokenizer trains reproducibly and passes held-out compression & special-token round-trip tests.
- [ ] Sequence packer generates ready-to-train binary/tensor shards with verified token alignment (`input_ids = tokens[:, :-1]`, `targets = tokens[:, 1:]`).
