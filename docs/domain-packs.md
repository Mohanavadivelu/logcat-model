# Pluggable Domain Packs Design

**Status:** Draft v0.1  
**Parent document:** [system-architecture.md](./system-architecture.md)  
**Related:** [data-and-tokenization.md](./data-and-tokenization.md)  
**Scope:** Schema, composition rules, state-machine definitions, and starter use cases for modular Android Domain Packs (`android-core`, `android-phone`, `android-automotive`, and `oem-adapter`).

---

## 1. Purpose & Composition Model

Android phones, tablets, infotainment head units (AAOS), and embedded Android devices share the same core framework but expose very different hardware subsystems, OEM services, and user journeys.

**Domain Packs** isolate all platform- and vendor-specific log knowledge into versioned, declarative configuration bundles so the core parser, journey engine, small model, and evidence validator remain completely platform-agnostic.

### Layering & Precedence

A runtime profile composes packs in layers (later layers extend or override earlier ones):

```text
1. android-core          (required base for every Android target)
2. <form-factor pack>    (e.g., android-phone OR android-automotive)
3. <oem-adapter>         (optional vendor/device-specific rules & tag overrides)
```

```mermaid
flowchart LR
    C["android-core<br/>(Lifecycle, Crash, ANR,<br/>Power, AudioFocus, BT Base)"]
    P["android-phone<br/>(Wi-Fi, Cellular, Camera,<br/>Biometrics, Wearables)"]
    A["android-automotive<br/>(DCSM, HFP/A2DP, USB,<br/>Android Auto, CarPlay, VHAL)"]
    O1["oem-adapter<br/>(e.g., vendor_phone_x)"]
    O2["oem-adapter<br/>(e.g., oem_hu_y)"]

    C --> P --> O1
    C --> A --> O2
```

### Merge Semantics
- **Additive by default:** Event rules, error codes, and use cases from child packs are added to the parent pack.
- **Explicit override:** A child pack may override a specific `rule_id` or `timeout_ms` (e.g., an OEM head unit using a 20s Bluetooth pairing timeout instead of 15s) by referencing the same ID with `override: true`.
- **Canonical ID stability:** Canonical `event` and `use_case` names are never renamed in-place across minor versions; deprecations are explicit so historical model training data and evaluation sets remain compatible.

---

## 2. Pack Directory Layout

Each Domain Pack is a self-contained directory (e.g., under `packs/`):

```text
packs/
├── android-core/
│   ├── pack.yaml            # Manifest, version, compatibility
│   ├── events.yaml          # Raw log -> normalized event rules
│   ├── use_cases.yaml       # Journey state machines, timeouts, failure codes
│   ├── noise_filters.yaml   # Low-value chatter rules & protected anchor tags
│   └── fixtures/            # Mandatory 5-archetype JSONL test cases
├── android-phone/
│   ├── pack.yaml
│   ├── events.yaml
│   ├── use_cases.yaml
│   └── fixtures/
├── android-automotive/
│   ├── pack.yaml
│   ├── events.yaml
│   ├── use_cases.yaml
│   └── fixtures/
└── oem-adapters/
    └── example-oem/
        ├── pack.yaml
        └── events.yaml
```

---

## 3. Pack Manifest & Event Rule Schema

### 3.1 Manifest (`pack.yaml`)

```yaml
pack_id: android-automotive
version: "0.1.0"
schema_version: "1.0"
extends:
  - android-core
target_platforms:
  - android_automotive
android_api_range:
  min: 30
  max: 36
description: "Android Automotive OS infotainment diagnostics (DCSM, BT, USB, Projection)."
```

### 3.2 Event Extraction Rules (`events.yaml`)

Event rules map parsed Logcat lines (or callbacks) into canonical normalized events while extracting **entity correlation keys** (such as `mac`, `ssid`, `package_name`, `session_id`) so concurrent journeys do not collide.

```yaml
schema_version: "1.0"
events:
  - rule_id: core_app_displayed
    event: APP_LAUNCH_COMPLETED
    domain: APP_LIFECYCLE
    category: terminal_success
    match:
      tags: ["ActivityTaskManager", "ActivityManager"]
      levels: ["I"]
      regex: 'Displayed (?P<package_name>[a-zA-Z0-9_.]+)/[^\s:]+: \+(?P<launch_ms>\d+)ms'
    correlation_keys: ["package_name"]

  - rule_id: core_fatal_exception
    event: APP_CRASH_FATAL
    domain: APP_LIFECYCLE
    category: terminal_failure
    match:
      tags: ["AndroidRuntime"]
      levels: ["E", "F"]
      regex: 'FATAL EXCEPTION: (?P<thread>\S+)'
    correlation_keys: ["pid"]

  - rule_id: phone_wifi_assoc_reject
    event: WIFI_ASSOCIATION_FAILED
    domain: WIFI
    category: terminal_failure
    match:
      tags: ["WifiClientModeImpl", "SupplicantStaIfaceHal"]
      levels: ["W", "E"]
      regex: 'AssocRejectEvent.*bssid=(?P<bssid><BSSID_\d+>).*status=(?P<status_code>\d+)'
    correlation_keys: ["bssid"]

  - rule_id: auto_bt_pairing_timeout
    event: BT_PAIRING_FAILED
    domain: BLUETOOTH
    category: terminal_failure
    match:
      tags: ["Bluetooth", "BluetoothBondStateMachine", "DCSM"]
      levels: ["W", "E"]
      regex: '(?i)pairing timeout.*?(?P<mac><MAC_\d+>)?'
    correlation_keys: ["mac"]
    attributes:
      error_code: PAIRING_TIMEOUT
```

**Rule matching invariants:**
- Regexes execute against **already-redacted** log messages (matching `<MAC_1>`, `<SSID_1>`, `<BSSID_1>`), so rules never rely on raw PII.
- Every emitted normalized event carries `source_line_ids`, `timestamp_ms`, `rule_id`, `pack_id`, `correlation_keys`, and `authority` (`parsed_log` or `callback`).

---

## 4. Use-Case State Machine Schema (`use_cases.yaml`)

Each use case defines a lightweight deterministic state machine used by the Journey Engine to track active journeys, handle concurrent entities, and enforce explicit failure/timeout rules.

### Required Fields
- `use_case_id`: Canonical identifier (shared with the small model's output taxonomy).
- `domain`: Subsystem category (`APP_LIFECYCLE`, `WIFI`, `BLUETOOTH`, `USB`, `PROJECTION`, etc.).
- `correlation_key`: Entity key binding events into the same journey instance (`package_name`, `mac`, `bssid`, `usb_port`, `session_id`).
- `start_events`: Events that open a new journey instance.
- `stages`: Ordered journey milestones (`name`, `events`, `optional`, `max_duration_ms`).
- `success_events`: Explicit completion signals → `status: SUCCESS`.
- `failure_events`: Explicit failure signals mapped to `(failure_stage, error_code)` → `status: FAILED`.
- `cancellation_events`: Explicit user/system cancellations → `status: CANCELLED` or mapped outcome (preventing false failure alarms).
- `timeout_rules`: Stage-specific elapsed `delta_ms` limits. **Only** when the log window extends past `start_ts + max_duration_ms` without progress does the engine mark a timeout failure; if the capture window simply ended earlier, status stays `IN_PROGRESS`.
- `negative_guards`: Events or context markers that disqualify a trace from being misclassified as this use case (e.g., auto-reconnect vs. manual pairing).

### Starter Cross-Platform Use-Case Definitions

#### 1. `APP_COLD_START` (`android-core` — Phones, Tablets, & Infotainment)
```yaml
use_case_id: APP_COLD_START
domain: APP_LIFECYCLE
correlation_key: package_name
start_events:
  - APP_START_REQUESTED
  - APP_PROCESS_STARTED
stages:
  - name: PROCESS_INIT
    events: [APP_PROCESS_STARTED]
    max_duration_ms: 5000
  - name: FIRST_FRAME_RENDER
    events: [APP_LAUNCH_COMPLETED]
    max_duration_ms: 8000
success_events:
  - APP_LAUNCH_COMPLETED
failure_events:
  - event: APP_CRASH_FATAL
    failure_stage: PROCESS_INIT
    error_code: FATAL_EXCEPTION
  - event: APP_ANR_DETECTED
    failure_stage: FIRST_FRAME_RENDER
    error_code: APPLICATION_NOT_RESPONDING
timeout_rules:
  - stage: FIRST_FRAME_RENDER
    after_ms: 10000
    error_code: APP_LAUNCH_TIMEOUT
```

#### 2. `WIFI_NETWORK_CONNECT` (`android-phone` — Smartphones & Tablets)
```yaml
use_case_id: WIFI_NETWORK_CONNECT
domain: WIFI
correlation_key: bssid
start_events:
  - WIFI_CONNECT_REQUESTED
stages:
  - name: ASSOCIATION
    events: [WIFI_ASSOCIATING, WIFI_ASSOCIATED]
    max_duration_ms: 8000
  - name: AUTHENTICATION
    events: [WIFI_AUTH_COMPLETED]
    max_duration_ms: 8000
  - name: IP_CONFIGURATION
    events: [WIFI_DHCP_COMPLETED, WIFI_NETWORK_VALIDATED]
    max_duration_ms: 10000
success_events:
  - WIFI_NETWORK_VALIDATED
failure_events:
  - event: WIFI_ASSOCIATION_FAILED
    failure_stage: ASSOCIATION
    error_code: WIFI_ASSOC_REJECTED
  - event: WIFI_AUTH_FAILED
    failure_stage: AUTHENTICATION
    error_code: WIFI_WRONG_PASSWORD_OR_AUTH
  - event: WIFI_DHCP_FAILED
    failure_stage: IP_CONFIGURATION
    error_code: WIFI_DHCP_TIMEOUT
negative_guards:
  - event: WIFI_BACKGROUND_SCAN_ONLY
    reason: "Periodic background Wi-Fi scan without user or framework connect attempt"
```

#### 3. `BLUETOOTH_DEVICE_PAIRING` (`android-core` + extended by `android-automotive` & `android-phone`)
```yaml
use_case_id: BLUETOOTH_DEVICE_PAIRING
domain: BLUETOOTH
correlation_key: mac
start_events:
  - BT_DISCOVERY_STARTED
  - BT_PAIRING_STARTED
stages:
  - name: DISCOVERY
    events: [BT_DISCOVERY_STARTED, BT_DEVICE_DISCOVERED]
    optional: true
    max_duration_ms: 12000
  - name: PAIRING
    events: [BT_PAIRING_STARTED, BT_BONDING_IN_PROGRESS]
    max_duration_ms: 15000
  - name: BONDED
    events: [BT_PAIRING_SUCCEEDED]
    max_duration_ms: 5000
success_events:
  - BT_PAIRING_SUCCEEDED
failure_events:
  - event: BT_DISCOVERY_TIMEOUT
    failure_stage: DISCOVERY
    error_code: DISCOVERY_TIMEOUT
  - event: BT_PAIRING_FAILED
    failure_stage: PAIRING
    error_code: PAIRING_TIMEOUT
  - event: BT_PAIRING_REJECTED
    failure_stage: PAIRING
    error_code: PAIRING_REJECTED
cancellation_events:
  - event: BT_PAIRING_CANCELLED
    error_code: USER_CANCELLED
negative_guards:
  - event: BT_AUTO_RECONNECT_TRIGGERED
    reason: "Automatic reconnect of already-bonded device is not a pairing journey"
```

---

## 5. How Domain Packs Interact With the Small Model & Validator

Domain Packs and the small model work together rather than duplicating effort:

```mermaid
flowchart TD
    L["Preprocessed Logs (with line_ids)"] --> N["Active Domain Pack Normalizer"]
    N -->|"Matched events"| S["Deterministic State Engine"]
    N -->|"Normalized events (may be partial/empty)"| M["Small Diagnostic Model"]
    L -->|"Raw logs (always included)"| M
    S -->|"Authoritative state + known taxonomy"| V["Evidence & Schema Validator"]
    M -->|"Proposed JSON diagnosis"| V
    V -->|"Verified"| R["Final Diagnostic Report"]
    V -->|"Contradiction / Invalid line_id"| D["Downgrade to Deterministic Partial / UNKNOWN"]
```

### Handling Two Real-World Regimes

| Regime | What Happens | `validation.authoritative_source` |
| --- | --- | --- |
| **Known Android/OEM logs** (Pack rules match) | Pack emits normalized events and deterministic state; model refines explanation, correlates surrounding raw context, and outputs structured JSON; validator checks strict consistency with deterministic state. | `"hybrid"` |
| **Unseen OEM tags / new Android API** (Pack rules partially or fully miss) | Raw logs still reach the small model; model identifies the likely use case/failure and cites raw `line_id`s; validator still enforces JSON schema, exact `line_id` existence, and logs `unmapped_tags` for future `oem-adapter` updates. | `"model_only"` |

This gives the system **graceful degradation**: deterministic precision where rules exist, and small-model adaptability where OEM logs drift.

---

## 6. v0.1 Starter Scope & Expansion Roadmap

To prove cross-platform adaptability immediately in v0.1 without over-scoping:

| Pack | v0.1 Starter Use Cases | v0.2+ Expansion |
| --- | --- | --- |
| **`android-core`** | `APP_COLD_START` (crash/ANR/timeout), `BLUETOOTH_DEVICE_PAIRING` (base AOSP BT) | Process death/OOM, Binder timeouts, Boot & Power/Doze, AudioFocus |
| **`android-phone`** | `WIFI_NETWORK_CONNECT`, `BT_AUDIO_CONNECT` (wearables/headphones) | Cellular/Modem call setup, Camera open/session, Biometrics, NFC, USB-C |
| **`android-automotive`** | `BLUETOOTH_DEVICE_PAIRING` (DCSM + HFP/A2DP extensions), `BT_PROFILE_CONNECT` | USB enumeration, Android Auto & CarPlay projection, Multi-zone Audio, Vehicle HAL |

---

## 7. Pack Authoring & CI Validation Checklist

Every new or updated Domain Pack must pass automated checks before merging:

- [ ] `pack.yaml`, `events.yaml`, and `use_cases.yaml` validate against the pack JSON Schema.
- [ ] All regex patterns compile cleanly and run only on redacted placeholders (`<MAC_n>`, `<SSID_n>`, etc.) with linear-time safety (no catastrophic backtracking).
- [ ] Every `failure_event` references a declared `stage` and registered `error_code`.
- [ ] Every use case includes a `fixtures/` suite covering all **5 archetypes**: `SUCCESS`, `FAILED`, `IN_PROGRESS`, `UNKNOWN`, and at least one **negative/confounder** trace.
- [ ] No breaking renames of existing canonical `event` or `use_case_id` identifiers without bumping the major `schema_version`.
