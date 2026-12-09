"""Canonical event, journey, and diagnostic report schemas."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


VALID_DIAGNOSTIC_STATUSES = frozenset({"SUCCESS", "FAILED", "IN_PROGRESS", "UNKNOWN"})
VALID_JOURNEY_STATUSES = frozenset({"SUCCESS", "FAILED", "IN_PROGRESS", "UNKNOWN", "CANCELLED"})


@dataclass(frozen=True)
class NormalizedEvent:
    """Canonical normalized event extracted from raw Android logs or callbacks."""

    event: str
    domain: str
    category: str
    timestamp_ms: int
    source_line_ids: Tuple[int, ...]
    tag: str
    rule_id: str
    pack_id: str
    correlation: Dict[str, str] = field(default_factory=dict)
    attributes: Dict[str, Any] = field(default_factory=dict)
    authority: str = "parsed_log"
    schema_version: str = "1.0"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event": self.event,
            "domain": self.domain,
            "category": self.category,
            "timestamp_ms": self.timestamp_ms,
            "source_line_ids": list(self.source_line_ids),
            "tag": self.tag,
            "rule_id": self.rule_id,
            "pack_id": self.pack_id,
            "correlation": dict(self.correlation),
            "attributes": dict(self.attributes),
            "authority": self.authority,
            "schema_version": self.schema_version,
        }


@dataclass(frozen=True)
class EvidenceItem:
    line_id: int
    supports: str

    def to_dict(self) -> Dict[str, Any]:
        return {"line_id": self.line_id, "supports": self.supports}


@dataclass(frozen=True)
class JourneyResult:
    """Deterministic journey evaluation produced by the Journey Engine."""

    use_case: str
    domain: str
    correlation_id: str
    status: str
    failure_stage: Optional[str]
    error_code: Optional[str]
    stages_reached: Tuple[str, ...]
    evidence: Tuple[EvidenceItem, ...]
    events: Tuple[NormalizedEvent, ...]
    start_ms: int
    end_ms: int
    guarded_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "use_case": self.use_case,
            "domain": self.domain,
            "correlation_id": self.correlation_id,
            "status": self.status,
            "failure_stage": self.failure_stage,
            "error_code": self.error_code,
            "stages_reached": list(self.stages_reached),
            "evidence": [e.to_dict() for e in self.evidence],
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "guarded_reason": self.guarded_reason,
        }


@dataclass(frozen=True)
class ValidationMetadata:
    status: str
    authoritative_source: str
    issues: Tuple[str, ...] = ()
    unmapped_tags: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "authoritative_source": self.authoritative_source,
            "issues": list(self.issues),
            "unmapped_tags": list(self.unmapped_tags),
        }


@dataclass(frozen=True)
class ValidatedDiagnosticReport:
    """Schema-compliant diagnostic output emitted after six-gate validation."""

    schema_version: str
    platform_profile: str
    software_version: Optional[str]
    use_case: str
    status: str
    failure_stage: Optional[str]
    error_code: Optional[str]
    evidence: Tuple[EvidenceItem, ...]
    explanation: str
    root_cause_hypothesis: Optional[str]
    unknowns: Tuple[str, ...]
    validation: ValidationMetadata
    confidence: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "platform_profile": self.platform_profile,
            "software_version": self.software_version,
            "use_case": self.use_case,
            "status": self.status,
            "failure_stage": self.failure_stage,
            "error_code": self.error_code,
            "evidence": [e.to_dict() for e in self.evidence],
            "explanation": self.explanation,
            "root_cause_hypothesis": self.root_cause_hypothesis,
            "unknowns": list(self.unknowns),
            "validation": self.validation.to_dict(),
            "confidence": self.confidence,
        }
