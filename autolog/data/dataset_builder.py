"""JSONL diagnostic dataset schemas, prompt serialization, and SFT tokenization."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from tokenizer.tokenizer_utils import (
    ASSISTANT_TOKEN,
    BOS_TOKEN,
    COMPONENT_TOKEN,
    DIAGNOSIS_TOKEN,
    EOS_TOKEN,
    EVENT_TOKEN,
    JSON_END_TOKEN,
    JSON_START_TOKEN,
    LOG_TOKEN,
    SYSTEM_TOKEN,
    TIMESTAMP_TOKEN,
    USER_TOKEN,
    AutoLogTokenizer,
)


DEFAULT_SYSTEM_PROMPT = (
    "Analyze the Android log sequence. Identify the use case, status, failure stage, "
    "exact evidence line IDs, and unknowns. Return schema-valid JSON only."
)

IGNORE_INDEX = -100


@dataclass(frozen=True)
class DiagnosticSample:
    """Canonical v1.0 JSONL sample for cross-platform Android diagnostics."""

    sample_id: str
    platform_profile: str
    android_api: int
    software_version: str
    domain: str
    input_mode: str  # "raw" | "normalized" | "mixed"
    provenance: Dict[str, Any]
    input_logs: List[Dict[str, Any]]
    normalized_events: List[Dict[str, Any]]
    expected_output: Dict[str, Any]
    schema_version: str = "1.0"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "schema_version": self.schema_version,
            "platform_profile": self.platform_profile,
            "android_api": self.android_api,
            "software_version": self.software_version,
            "domain": self.domain,
            "input_mode": self.input_mode,
            "provenance": dict(self.provenance),
            "input_logs": [dict(r) for r in self.input_logs],
            "normalized_events": [dict(e) for e in self.normalized_events],
            "expected_output": dict(self.expected_output),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DiagnosticSample":
        return cls(
            sample_id=str(data["sample_id"]),
            schema_version=str(data.get("schema_version", "1.0")),
            platform_profile=str(data["platform_profile"]),
            android_api=int(data.get("android_api", 34)),
            software_version=str(data.get("software_version", "unknown")),
            domain=str(data.get("domain", "UNKNOWN")),
            input_mode=str(data.get("input_mode", "mixed")),
            provenance=dict(data.get("provenance", {})),
            input_logs=[dict(r) for r in data.get("input_logs", [])],
            normalized_events=[dict(e) for e in data.get("normalized_events", [])],
            expected_output=dict(data.get("expected_output", {})),
        )


def serialize_diagnostic_prompt(
    sample: Union[DiagnosticSample, Mapping[str, Any]],
    *,
    include_target: bool = True,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> str:
    """Serialize a DiagnosticSample into the canonical special-token prompt format."""
    obj = sample if isinstance(sample, DiagnosticSample) else DiagnosticSample.from_dict(sample)
    mode = obj.input_mode
    if mode not in ("raw", "normalized", "mixed"):
        raise ValueError(f"Unsupported input_mode: {mode}")

    lines: List[str] = [
        f"{BOS_TOKEN}{SYSTEM_TOKEN}",
        system_prompt,
        USER_TOKEN,
        f"platform={obj.platform_profile} api={obj.android_api} sw={obj.software_version}",
    ]

    if mode in ("raw", "mixed"):
        for rec in obj.input_logs:
            lid = rec["line_id"]
            ts = rec.get("timestamp_ms", 0)
            lvl = rec.get("level", "I")
            tag = rec.get("tag", "UNKNOWN")
            msg = rec.get("message", "")
            rep = int(rec.get("repeat_count", 1))
            rep_suffix = f" [x{rep}]" if rep > 1 else ""
            lines.append(
                f"{LOG_TOKEN}L{lid} {TIMESTAMP_TOKEN}+{ts}ms {lvl} {COMPONENT_TOKEN}{tag}: {msg}{rep_suffix}"
            )

    if mode in ("normalized", "mixed"):
        for ev in obj.normalized_events:
            ev_name = ev["event"]
            src_ids = ",".join(f"L{i}" for i in ev.get("source_line_ids", []))
            lines.append(f"{EVENT_TOKEN}{ev_name} [{src_ids}]")

    if include_target:
        compact_json = json.dumps(obj.expected_output, ensure_ascii=False, separators=(",", ":"))
        lines.append(f"{ASSISTANT_TOKEN}{DIAGNOSIS_TOKEN}{JSON_START_TOKEN}")
        lines.append(compact_json)
        lines.append(f"{JSON_END_TOKEN}{EOS_TOKEN}")
    else:
        lines.append(f"{ASSISTANT_TOKEN}{DIAGNOSIS_TOKEN}{JSON_START_TOKEN}")

    return "\n".join(lines)


def tokenize_sft_sample(
    sample: Union[DiagnosticSample, Mapping[str, Any]],
    tokenizer: AutoLogTokenizer,
    *,
    max_seq_len: Optional[int] = None,
) -> Tuple[List[int], List[int]]:
    """Tokenize an SFT sample into aligned (input_ids, labels) with prompt tokens masked (-100).

    When ``max_seq_len`` is exceeded, the prompt is trimmed before trimming the target so
    ``<|diagnosis|>`` and the JSON diagnostic completion are always preserved.
    """
    text = serialize_diagnostic_prompt(sample, include_target=True)
    tokens = tokenizer.encode(text)

    diag_id = tokenizer.diagnosis_id
    try:
        diag_idx = tokens.index(diag_id)
    except ValueError as exc:
        raise ValueError("Serialized SFT sample is missing <|diagnosis|> boundary token") from exc

    if max_seq_len is not None and len(tokens) > max_seq_len + 1:
        max_total = max_seq_len + 1
        prompt_tokens = tokens[:diag_idx]
        target_tokens = tokens[diag_idx:]
        if len(target_tokens) >= max_total:
            target_tokens = target_tokens[: max_total - 1]
        prompt_budget = max(1, max_total - len(target_tokens))
        if len(prompt_tokens) > prompt_budget:
            head_len = min(16, prompt_budget // 4)
            tail_len = prompt_budget - head_len
            prompt_tokens = prompt_tokens[:head_len] + prompt_tokens[-tail_len:]
        tokens = prompt_tokens + target_tokens
        diag_idx = len(prompt_tokens)

    if len(tokens) < 2:
        raise ValueError("Tokenized SFT sample must have at least 2 tokens")

    input_ids = tokens[:-1]
    labels = list(tokens[1:])
    # Mask every target position before predicting the first token after <|diagnosis|>
    for i in range(min(diag_idx, len(labels))):
        labels[i] = IGNORE_INDEX
    return input_ids, labels


def save_jsonl_samples(
    samples: Sequence[Union[DiagnosticSample, Mapping[str, Any]]],
    path: Union[str, Path],
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for s in samples:
            row = s.to_dict() if isinstance(s, DiagnosticSample) else dict(s)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out


def load_jsonl_samples(path: Union[str, Path]) -> List[DiagnosticSample]:
    samples: List[DiagnosticSample] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            samples.append(DiagnosticSample.from_dict(json.loads(line)))
    return samples


def build_starter_corpus_samples() -> List[DiagnosticSample]:
    """Create cross-platform starter samples (phone + automotive + core) covering all 5 archetypes."""
    return [
        # 1. Android Phone — Wi-Fi FAILED (Association Rejected)
        DiagnosticSample(
            sample_id="PHONE_WIFI_0001",
            platform_profile="android_phone",
            android_api=35,
            software_version="AP3A.241005.015",
            domain="WIFI",
            input_mode="mixed",
            provenance={"source": "starter_fixture", "session_id": "sess_phone_wifi_fail"},
            input_logs=[
                {"line_id": 201, "timestamp_ms": 0, "level": "I", "tag": "WifiService", "message": "connect networkId=4 ssid=<SSID_1> bssid=<BSSID_1>"},
                {"line_id": 204, "timestamp_ms": 320, "level": "I", "tag": "WifiClientModeImpl", "message": "Associating bssid=<BSSID_1>"},
                {"line_id": 211, "timestamp_ms": 1850, "level": "W", "tag": "WifiClientModeImpl", "message": "AssocRejectEvent bssid=<BSSID_1> status=17"},
            ],
            normalized_events=[
                {"event": "WIFI_CONNECT_REQUESTED", "timestamp_ms": 0, "source_line_ids": [201]},
                {"event": "WIFI_ASSOCIATION_FAILED", "timestamp_ms": 1850, "source_line_ids": [211]},
            ],
            expected_output={
                "use_case": "WIFI_NETWORK_CONNECT",
                "status": "FAILED",
                "failure_stage": "ASSOCIATION",
                "error_code": "WIFI_ASSOC_REJECTED",
                "evidence": [
                    {"line_id": 201, "supports": "WIFI_CONNECT_REQUESTED"},
                    {"line_id": 211, "supports": "WIFI_ASSOCIATION_FAILED"},
                ],
                "explanation": "Wi-Fi connection to <SSID_1> was initiated, but association was rejected with status 17.",
                "root_cause_hypothesis": "Access point rejected association.",
                "unknowns": ["Access-point side logs are not available."],
            },
        ),
        # 2. Android Automotive — Bluetooth Pairing FAILED (Timeout)
        DiagnosticSample(
            sample_id="AUTO_BT_0001",
            platform_profile="android_automotive",
            android_api=34,
            software_version="HU_5.2.1",
            domain="BLUETOOTH",
            input_mode="mixed",
            provenance={"source": "starter_fixture", "session_id": "sess_auto_bt_fail"},
            input_logs=[
                {"line_id": 101, "timestamp_ms": 0, "level": "I", "tag": "DCSM", "message": "Bluetooth discovery started"},
                {"line_id": 102, "timestamp_ms": 1000, "level": "I", "tag": "Bluetooth", "message": "Device discovered <MAC_1>"},
                {"line_id": 103, "timestamp_ms": 2000, "level": "I", "tag": "Bluetooth", "message": "Pairing initiated <MAC_1>"},
                {"line_id": 104, "timestamp_ms": 17000, "level": "E", "tag": "Bluetooth", "message": "Pairing timeout <MAC_1>"},
            ],
            normalized_events=[
                {"event": "BT_DISCOVERY_STARTED", "timestamp_ms": 0, "source_line_ids": [101]},
                {"event": "BT_DEVICE_DISCOVERED", "timestamp_ms": 1000, "source_line_ids": [102]},
                {"event": "BT_PAIRING_STARTED", "timestamp_ms": 2000, "source_line_ids": [103]},
                {"event": "BT_PAIRING_FAILED", "timestamp_ms": 17000, "source_line_ids": [104]},
            ],
            expected_output={
                "use_case": "BLUETOOTH_DEVICE_PAIRING",
                "status": "FAILED",
                "failure_stage": "PAIRING",
                "error_code": "PAIRING_TIMEOUT",
                "evidence": [
                    {"line_id": 103, "supports": "BT_PAIRING_STARTED"},
                    {"line_id": 104, "supports": "BT_PAIRING_FAILED"},
                ],
                "explanation": "Pairing was initiated for <MAC_1> and timed out after 15 seconds.",
                "root_cause_hypothesis": "Pairing did not complete before timeout.",
                "unknowns": ["Remote device pairing prompt response is not logged."],
            },
        ),
        # 3. Android Core — App Cold Start SUCCESS
        DiagnosticSample(
            sample_id="CORE_APP_0001",
            platform_profile="android_phone",
            android_api=35,
            software_version="AP3A.241005.015",
            domain="APP_LIFECYCLE",
            input_mode="raw",
            provenance={"source": "starter_fixture", "session_id": "sess_core_app_ok"},
            input_logs=[
                {"line_id": 10, "timestamp_ms": 0, "level": "I", "tag": "ActivityTaskManager", "message": "START u0 {cmp=com.demo.maps/.Main}"},
                {"line_id": 11, "timestamp_ms": 350, "level": "I", "tag": "ActivityManager", "message": "Start proc 3100:com.demo.maps/u0a99"},
                {"line_id": 12, "timestamp_ms": 980, "level": "I", "tag": "ActivityTaskManager", "message": "Displayed com.demo.maps/.Main: +980ms"},
            ],
            normalized_events=[],
            expected_output={
                "use_case": "APP_COLD_START",
                "status": "SUCCESS",
                "failure_stage": None,
                "error_code": None,
                "evidence": [
                    {"line_id": 10, "supports": "APP_START_REQUESTED"},
                    {"line_id": 12, "supports": "APP_LAUNCH_COMPLETED"},
                ],
                "explanation": "com.demo.maps launched and displayed its first frame in 980ms.",
                "root_cause_hypothesis": None,
                "unknowns": [],
            },
        ),
        # 4. Android Automotive — Incomplete IN_PROGRESS
        DiagnosticSample(
            sample_id="AUTO_BT_0002",
            platform_profile="android_automotive",
            android_api=34,
            software_version="HU_5.2.1",
            domain="BLUETOOTH",
            input_mode="mixed",
            provenance={"source": "starter_fixture", "session_id": "sess_auto_bt_inprog"},
            input_logs=[
                {"line_id": 301, "timestamp_ms": 0, "level": "I", "tag": "Bluetooth", "message": "Pairing initiated <MAC_1>"},
                {"line_id": 302, "timestamp_ms": 3000, "level": "I", "tag": "Bluetooth", "message": "Bond state changed to BONDING <MAC_1>"},
            ],
            normalized_events=[
                {"event": "BT_PAIRING_STARTED", "timestamp_ms": 0, "source_line_ids": [301]},
                {"event": "BT_BONDING_IN_PROGRESS", "timestamp_ms": 3000, "source_line_ids": [302]},
            ],
            expected_output={
                "use_case": "BLUETOOTH_DEVICE_PAIRING",
                "status": "IN_PROGRESS",
                "failure_stage": None,
                "error_code": None,
                "evidence": [
                    {"line_id": 301, "supports": "BT_PAIRING_STARTED"},
                    {"line_id": 302, "supports": "BT_BONDING_IN_PROGRESS"},
                ],
                "explanation": "Pairing entered BONDING state; capture ended after 3 seconds before completion or timeout.",
                "root_cause_hypothesis": None,
                "unknowns": ["Final pairing outcome occurred outside this log window."],
            },
        ),
        # 5. Negative / Confounder — UNKNOWN (Background Auto-Reconnect)
        DiagnosticSample(
            sample_id="AUTO_BT_0003",
            platform_profile="android_automotive",
            android_api=34,
            software_version="HU_5.2.1",
            domain="BLUETOOTH",
            input_mode="mixed",
            provenance={"source": "starter_fixture", "session_id": "sess_auto_bt_confounder"},
            input_logs=[
                {"line_id": 401, "timestamp_ms": 0, "level": "I", "tag": "DCSM", "message": "Auto-reconnect triggered for <MAC_1>"},
            ],
            normalized_events=[
                {"event": "BT_AUTO_RECONNECT_TRIGGERED", "timestamp_ms": 0, "source_line_ids": [401]},
            ],
            expected_output={
                "use_case": "UNKNOWN",
                "status": "UNKNOWN",
                "failure_stage": None,
                "error_code": None,
                "evidence": [{"line_id": 401, "supports": "BT_AUTO_RECONNECT_TRIGGERED"}],
                "explanation": "Only background auto-reconnect was observed; no user-initiated pairing or failure occurred.",
                "root_cause_hypothesis": None,
                "unknowns": ["No target user-initiated journey or failure is present in this window."],
            },
        ),
    ]
