"""End-to-end hybrid diagnostic pipeline combining deterministic engine, model, and validator."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Iterable, List, Optional, Tuple

from autolog.data.dataset_builder import DiagnosticSample, serialize_diagnostic_prompt
from autolog.data.log_parser import LogRecord, parse_log_lines
from autolog.data.sanitizer import SessionSanitizer, sanitize_records
from autolog.diagnostics.event_normalizer import EventNormalizer, NormalizationOutput
from autolog.diagnostics.event_schema import (
    JourneyResult,
    ValidatedDiagnosticReport,
    ValidationMetadata,
)
from autolog.diagnostics.evidence_validator import EvidenceValidator
from autolog.diagnostics.pack_loader import ResolvedDomainPack, load_domain_pack
from autolog.diagnostics.usecase_engine import JourneyEngine
from autolog.inference.generate import generate_text
from autolog.inference.llm_backends import TextGenerationBackend
from autolog.model.model import AutoLogR1
from tokenizer.tokenizer_utils import AutoLogTokenizer, JSON_END_TOKEN, JSON_START_TOKEN


@dataclass(frozen=True)
class PipelineAnalysis:
    sanitized_logs: Tuple[LogRecord, ...]
    normalization: NormalizationOutput
    journeys: Tuple[JourneyResult, ...]
    report: ValidatedDiagnosticReport
    raw_model_output: Optional[str] = None


class HybridDiagnosticPipeline:
    """Runs parsing -> PII redaction -> Domain Pack normalization -> Journey Engine -> Model -> 6-Gate Validator."""

    def __init__(
        self,
        pack: ResolvedDomainPack,
        *,
        model: Optional[AutoLogR1] = None,
        tokenizer: Optional[AutoLogTokenizer] = None,
        backend: Optional[TextGenerationBackend] = None,
        platform_profile: Optional[str] = None,
    ) -> None:
        self.pack = pack
        self.model = model
        self.tokenizer = tokenizer
        self.backend = backend
        self.platform_profile = platform_profile or pack.profile_id.replace("-", "_")
        self.normalizer = EventNormalizer(pack)
        self.engine = JourneyEngine(pack)
        self.validator = EvidenceValidator(pack)

    @classmethod
    def from_profile(
        cls,
        pack_id: str,
        *,
        oem_adapter: Optional[str] = None,
        model: Optional[AutoLogR1] = None,
        tokenizer: Optional[AutoLogTokenizer] = None,
        backend: Optional[TextGenerationBackend] = None,
    ) -> "HybridDiagnosticPipeline":
        pack = load_domain_pack(pack_id, oem_adapter=oem_adapter)
        return cls(pack, model=model, tokenizer=tokenizer, backend=backend)

    def analyze_lines(
        self,
        lines: Iterable[str],
        *,
        android_api: int = 34,
        software_version: Optional[str] = None,
        start_line_id: int = 1,
        max_new_tokens: int = 160,
    ) -> PipelineAnalysis:
        parsed = parse_log_lines(lines, start_line_id=start_line_id)
        sanitized, _ = sanitize_records(parsed, SessionSanitizer())
        norm = self.normalizer.normalize(sanitized)
        window_end_ms = max((r.timestamp_ms for r in sanitized), default=0)
        journeys = tuple(self.engine.evaluate(norm.events, window_end_ms=window_end_ms))

        if self.backend is not None or (self.model is not None and self.tokenizer is not None):
            sample = DiagnosticSample(
                sample_id="LIVE_DIAGNOSIS",
                platform_profile=self.platform_profile,
                android_api=android_api,
                software_version=software_version or "unknown",
                domain=journeys[0].domain if journeys else "UNKNOWN",
                input_mode="mixed" if norm.events else "raw",
                provenance={"source": "live_pipeline"},
                input_logs=[r.to_dict() for r in sanitized],
                normalized_events=[e.to_dict() for e in norm.events],
                expected_output={},
            )
            prompt = serialize_diagnostic_prompt(sample, include_target=False)
            if self.backend is not None:
                generated = self.backend.generate(
                    prompt, max_new_tokens=max_new_tokens, temperature=0.0
                )
            else:
                assert self.model is not None and self.tokenizer is not None
                generated = generate_text(
                    self.model,
                    self.tokenizer,
                    prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=0.0,
                )
            raw_out = generated if JSON_START_TOKEN in generated else f"{JSON_START_TOKEN}{generated}"
            if JSON_END_TOKEN not in raw_out:
                raw_out = f"{raw_out}{JSON_END_TOKEN}"
            report = self.validator.validate(
                raw_out,
                input_logs=sanitized,
                platform_profile=self.platform_profile,
                software_version=software_version,
                normalized_events=norm.events,
                deterministic_journeys=journeys,
                unmapped_tags=norm.unmapped_tags,
            )
            return PipelineAnalysis(
                sanitized_logs=tuple(sanitized),
                normalization=norm,
                journeys=journeys,
                report=report,
                raw_model_output=raw_out,
            )

        # Deterministic-only baseline mode
        if journeys:
            primary = journeys[0]
            mapped_status = "UNKNOWN" if primary.status == "CANCELLED" else primary.status
            payload = {
                "use_case": primary.use_case,
                "status": mapped_status,
                "failure_stage": primary.failure_stage,
                "error_code": primary.error_code,
                "evidence": [e.to_dict() for e in primary.evidence],
                "explanation": (
                    f"Deterministic diagnosis: {primary.use_case} ({primary.correlation_id}) "
                    f"reached stages {list(primary.stages_reached)} with status {primary.status}."
                ),
                "root_cause_hypothesis": None,
                "unknowns": (
                    [f"Journey was explicitly cancelled ({primary.error_code})."]
                    if primary.status == "CANCELLED"
                    else []
                ),
            }
            report = self.validator.validate(
                json.dumps(payload),
                input_logs=sanitized,
                platform_profile=self.platform_profile,
                software_version=software_version,
                normalized_events=norm.events,
                deterministic_journeys=journeys,
                unmapped_tags=norm.unmapped_tags,
            )
            # Tag clearly as pure deterministic baseline
            report = ValidatedDiagnosticReport(
                schema_version=report.schema_version,
                platform_profile=report.platform_profile,
                software_version=report.software_version,
                use_case=report.use_case,
                status=report.status,
                failure_stage=report.failure_stage,
                error_code=report.error_code,
                evidence=report.evidence,
                explanation=report.explanation,
                root_cause_hypothesis=report.root_cause_hypothesis,
                unknowns=report.unknowns,
                validation=ValidationMetadata(
                    status=report.validation.status,
                    authoritative_source="deterministic",
                    issues=report.validation.issues,
                    unmapped_tags=norm.unmapped_tags,
                ),
                confidence=None,
            )
        else:
            report = ValidatedDiagnosticReport(
                schema_version=self.pack.schema_version,
                platform_profile=self.platform_profile,
                software_version=software_version,
                use_case="UNKNOWN",
                status="UNKNOWN",
                failure_stage=None,
                error_code=None,
                evidence=(),
                explanation="No known use-case journey matched the active Domain Pack.",
                root_cause_hypothesis=None,
                unknowns=("No matched deterministic journey in this log window.",),
                validation=ValidationMetadata(
                    status="PASSED",
                    authoritative_source="deterministic",
                    issues=(),
                    unmapped_tags=norm.unmapped_tags,
                ),
                confidence=None,
            )

        return PipelineAnalysis(
            sanitized_logs=tuple(sanitized),
            normalization=norm,
            journeys=journeys,
            report=report,
            raw_model_output=None,
        )
