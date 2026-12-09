"""Session-consistent PII and secret redaction for cross-platform Android logs."""

from __future__ import annotations

from dataclasses import replace
import re
from typing import Dict, List, Optional, Sequence, Tuple

from autolog.data.log_parser import LogRecord


# Secrets (always replaced with <SECRET>)
_BEARER_RE = re.compile(r"(?i)\b(Bearer\s+)[A-Za-z0-9\-._~+/]+=*")
_KV_SECRET_RE = re.compile(
    r"(?i)\b(api[_-]?key|access[_-]?token|refresh[_-]?token|auth[_-]?token|password|passwd|secret|cookie)\s*([=:])\s*([^\s,;\"']+)"
)

# Labeled identifiers (matched before generic patterns so labels stay intact)
_BSSID_KV_RE = re.compile(
    r"(?i)\b(bssid\s*[=:]\s*)([0-9a-f]{2}(?::[0-9a-f]{2}){5})\b"
)
_SSID_KV_RE = re.compile(
    r"(?i)\b(ssid\s*[=:]\s*)(?:\"([^\"]+)\"|'([^']+)'|([^\s,;]+))"
)
_BT_NAME_KV_RE = re.compile(
    r"(?i)\b((?:bt_name|device_name|friendly_name|remote_name)\s*[=:]\s*)(?:\"([^\"]+)\"|'([^']+)'|([^\s,;]+))"
)
_VIN_KV_RE = re.compile(r"(?i)\b(vin\s*[=:]\s*)([A-HJ-NPR-Z0-9]{17})\b")
_IMEI_KV_RE = re.compile(r"(?i)\b((?:imei|imsi|iccid)\s*[=:]\s*)(\d{14,20})\b")

# Generic entity patterns
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_MAC_RE = re.compile(r"\b(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}\b")
_IPV4_RE = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")
_GPS_RE = re.compile(
    r"(?i)(?:lat(?:itude)?\s*[=:]\s*-?\d{1,2}\.\d{4,}[,\s]+lon(?:gitude)?\s*[=:]\s*-?\d{1,3}\.\d{4,})"
    r"|(?:\b-?(?:[1-8]?\d\.\d{4,})\s*,\s*-?(?:1[0-7]\d|[1-9]?\d)\.\d{4,}\b)"
)
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}(?!\w)"
)
# Standalone 17-char VIN containing at least one letter and one digit (excludes pure hex/words)
_STANDALONE_VIN_RE = re.compile(r"\b(?=[A-HJ-NPR-Z0-9]{17}\b)(?=.*[A-HJ-NPR-Z])(?=.*\d)[A-HJ-NPR-Z0-9]{17}\b")
# Standalone 15-digit IMEI
_STANDALONE_IMEI_RE = re.compile(r"\b\d{15}\b")


class SessionSanitizer:
    """Deterministically pseudonymizes PII within a session so entity correlation survives."""

    def __init__(self) -> None:
        self._maps: Dict[str, Dict[str, str]] = {}

    def _token(self, category: str, raw_value: str) -> str:
        key = raw_value.strip().lower()
        cat_map = self._maps.setdefault(category, {})
        if key not in cat_map:
            cat_map[key] = f"<{category}_{len(cat_map) + 1}>"
        return cat_map[key]

    def sanitize_text(self, text: str) -> str:
        # 1. Secrets first (non-reversible)
        text = _BEARER_RE.sub(r"\1<SECRET>", text)
        text = _KV_SECRET_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}<SECRET>", text)

        # 2. Labeled identifiers
        text = _BSSID_KV_RE.sub(
            lambda m: f"{m.group(1)}{self._token('BSSID', m.group(2))}", text
        )

        def _replace_quoted_kv(category: str):
            def _inner(m: re.Match[str]) -> str:
                prefix = m.group(1)
                if m.group(2) is not None:
                    val = m.group(2)
                    if val.startswith(f"<{category}_"):
                        return m.group(0)
                    return f'{prefix}"{self._token(category, val)}"'
                if m.group(3) is not None:
                    val = m.group(3)
                    if val.startswith(f"<{category}_"):
                        return m.group(0)
                    return f"{prefix}'{self._token(category, val)}'"
                val = m.group(4)
                if val.startswith(f"<{category}_"):
                    return m.group(0)
                return f"{prefix}{self._token(category, val)}"

            return _inner

        text = _SSID_KV_RE.sub(_replace_quoted_kv("SSID"), text)
        text = _BT_NAME_KV_RE.sub(_replace_quoted_kv("BT_NAME"), text)
        text = _VIN_KV_RE.sub(
            lambda m: f"{m.group(1)}{self._token('VIN', m.group(2))}", text
        )
        text = _IMEI_KV_RE.sub(
            lambda m: f"{m.group(1)}{self._token('DEVICE_ID', m.group(2))}", text
        )

        # 3. Generic entities
        text = _EMAIL_RE.sub(lambda m: self._token("EMAIL", m.group(0)), text)
        text = _MAC_RE.sub(lambda m: self._token("MAC", m.group(0)), text)

        def _replace_ip(m: re.Match[str]) -> str:
            ip = m.group(0)
            if ip == "127.0.0.1" or ip == "0.0.0.0":
                return ip
            return self._token("IP", ip)

        text = _IPV4_RE.sub(_replace_ip, text)
        text = _GPS_RE.sub(lambda m: self._token("GPS", m.group(0)), text)
        text = _PHONE_RE.sub(lambda m: self._token("PHONE", m.group(0)), text)
        text = _STANDALONE_VIN_RE.sub(lambda m: self._token("VIN", m.group(0)), text)
        text = _STANDALONE_IMEI_RE.sub(lambda m: self._token("DEVICE_ID", m.group(0)), text)
        return text

    def sanitize_records(self, records: Sequence[LogRecord]) -> List[LogRecord]:
        return [replace(rec, message=self.sanitize_text(rec.message)) for rec in records]

    @property
    def entity_counts(self) -> Dict[str, int]:
        return {cat: len(mapping) for cat, mapping in self._maps.items()}


def sanitize_records(
    records: Sequence[LogRecord], sanitizer: Optional[SessionSanitizer] = None
) -> Tuple[List[LogRecord], SessionSanitizer]:
    """Convenience wrapper returning sanitized records and the active SessionSanitizer."""
    active = sanitizer or SessionSanitizer()
    return active.sanitize_records(records), active


def scan_for_pii(text: str) -> List[str]:
    """Detect any remaining unredacted PII or secret categories in text."""
    findings: List[str] = []
    for m in _BEARER_RE.finditer(text):
        if m.group(0).strip().split()[-1] != "<SECRET>":
            findings.append("SECRET")
            break
    if "SECRET" not in findings:
        for m in _KV_SECRET_RE.finditer(text):
            if m.group(3) != "<SECRET>":
                findings.append("SECRET")
                break
    if _EMAIL_RE.search(text):
        findings.append("EMAIL")
    if _MAC_RE.search(text):
        findings.append("MAC")
    for m in _IPV4_RE.finditer(text):
        if m.group(0) not in ("127.0.0.1", "0.0.0.0"):
            findings.append("IP")
            break
    if _GPS_RE.search(text):
        findings.append("GPS")
    if _PHONE_RE.search(text):
        findings.append("PHONE")
    if _STANDALONE_VIN_RE.search(text):
        findings.append("VIN")
    if _STANDALONE_IMEI_RE.search(text):
        findings.append("DEVICE_ID")
    return sorted(set(findings))
