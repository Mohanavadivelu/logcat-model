"""Six-gate deterministic Evidence & Schema Validator for diagnostic outputs."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from autolog.data.log_parser import LogRecord
from autolog.diagnostics.event_schema import (
    VALID_DIAGNOSTIC_STATUSES,
    EvidenceItem,
    JourneyResult,
    NormalizedEvent,
    ValidatedDiagnosticReport,
    ValidationMetadata,
)
from autolog.diagnostics.pack_loader import ResolvedDomainPack


_JSON_BLOCK_RE = re.compile(r"<\|json_start\|>\s*(.*?)\s*<\|json_end\|>", re.DOTALL)
_REQUIRED_FIELDS = ("use_case", "status", "evidence", "explanation", "unknowns")


class EvidenceValidator:
    """Enforces the six-gate validation pipeline on raw model diagnostic outputs."""

    def __init__(
        self,
        pack: Optional[ResolvedDomainPack] = None,
        *,
        schema_version: str = "1.0",
    ) -> None:
        self.pack = pack
        self.schema_version = schema_version

    def validate(
        self,
        raw_model_output: str,
        *,
        input_logs: Sequence[LogRecord],
        platform_profile: str,
        software_version: Optional[str] = None,
        normalized_events: Sequence[NormalizedEvent] = (),
        deterministic_journeys: Sequence[JourneyResult] = (),
        unmapped_tags: Sequence[str] = (),
        calibrated_confidence: Optional[float] = None,
    ) -> ValidatedDiagnosticReport:
        issues: List[str] = []
        valid_line_ids = {rec.line_id for rec in input_logs}
        unmapped_tuple = tuple(sorted(set(unmapped_tags)))

        # --- Gate 1: Delimiter extraction & strict JSON parsing ---
        parsed, parse_err = self._extract_and_parse_json(raw_model_output)
        if parse_err or parsed is None:
            issues.append(f"Gate 1 failed: {parse_err}")
            return self._fallback_report(
                validation_status="REJECTED_SCHEMA",
                platform_profile=platform_profile,
                software_version=software_version,
                deterministic_journeys=deterministic_journeys,
                issues=issues,
                unmapped_tags=unmapped_tuple,
            )

        # --- Gate 2: Schema & taxonomy validation ---
        schema_errors = self._validate_schema_and_taxonomy(parsed)
        if schema_errors:
            issues.extend(f"Gate 2 failed: {e}" for e in schema_errors)
            return self._fallback_report(
                validation_status="REJECTED_SCHEMA",
                platform_profile=platform_profile,
                software_version=software_version,
                deterministic_journeys=deterministic_journeys,
                issues=issues,
                unmapped_tags=unmapped_tuple,
            )

        use_case = str(parsed["use_case"])
        status = str(parsed["status"])
        failure_stage = parsed.get("failure_stage")
        error_code = parsed.get("error_code")
        explanation = str(parsed["explanation"])
        root_cause_hypothesis = parsed.get("root_cause_hypothesis")
        unknowns = tuple(str(u) for u in parsed["unknowns"])
        evidence_items = tuple(
            EvidenceItem(line_id=int(item["line_id"]), supports=str(item["supports"]))
            for item in parsed["evidence"]
        )

        # --- Gate 3: Exact line_id existence check ---
        missing_ids = [item.line_id for item in evidence_items if item.line_id not in valid_line_ids]
        if missing_ids:
            issues.append(
                f"Gate 3 failed: cited line_id(s) {missing_ids} do not exist in input logs"
            )
            return self._fallback_report(
                validation_status="DOWNGRADED_TO_UNKNOWN",
                platform_profile=platform_profile,
                software_version=software_version,
                deterministic_journeys=deterministic_journeys,
                issues=issues,
                unmapped_tags=unmapped_tuple,
                force_unknown_if_no_deterministic=True,
            )

        # --- Gate 4: Evidence grounding check ---
        grounding_errors = self._check_evidence_grounding(
            status=status,
            evidence=evidence_items,
            normalized_events=normalized_events,
        )
        if grounding_errors:
            issues.extend(f"Gate 4 failed: {e}" for e in grounding_errors)
            return self._fallback_report(
                validation_status="DOWNGRADED_TO_UNKNOWN",
                platform_profile=platform_profile,
                software_version=software_version,
                deterministic_journeys=deterministic_journeys,
                issues=issues,
                unmapped_tags=unmapped_tuple,
                force_unknown_if_no_deterministic=True,
            )

        # --- Gate 5: Authoritative deterministic state consistency check ---
        matched_journey = self._find_matching_journey(use_case, deterministic_journeys)
        if matched_journey is not None:
            consistency_err = self._check_state_consistency(
                model_status=status,
                model_failure_stage=failure_stage,
                journey=matched_journey,
            )
            if consistency_err:
                issues.append(f"Gate 5 failed: {consistency_err}")
                return self._report_from_journey(
                    journey=matched_journey,
                    validation_status="DOWNGRADED_TO_DETERMINISTIC",
                    platform_profile=platform_profile,
                    software_version=software_version,
                    issues=issues,
                    unmapped_tags=unmapped_tuple,
                )

        # --- Gate 6: Overclaim & confidence guard ---
        raw_conf = parsed.get("confidence")
        if raw_conf is not None and calibrated_confidence is None:
            issues.append(
                "Gate 6 guard: stripped uncalibrated model-emitted confidence value"
            )
        final_confidence = calibrated_confidence

        final_unknowns = list(unknowns)
        if status == "FAILED" and root_cause_hypothesis and not final_unknowns:
            final_unknowns.append(
                "Root-cause hypothesis is inferred from observed log symptoms and not directly proven."
            )
            issues.append("Gate 6 guard: added default uncertainty note for unverified hypothesis")

        if normalized_events or deterministic_journeys:
            val_status = "PASSED"
            auth_source = "hybrid"
        else:
            val_status = "PASSED_MODEL_ONLY"
            auth_source = "model_only"

        return ValidatedDiagnosticReport(
            schema_version=self.schema_version,
            platform_profile=platform_profile,
            software_version=software_version,
            use_case=use_case,
            status=status,
            failure_stage=failure_stage,
            error_code=error_code,
            evidence=evidence_items,
            explanation=explanation,
            root_cause_hypothesis=root_cause_hypothesis,
            unknowns=tuple(final_unknowns),
            validation=ValidationMetadata(
                status=val_status,
                authoritative_source=auth_source,
                issues=tuple(issues),
                unmapped_tags=unmapped_tuple,
            ),
            confidence=final_confidence,
        )

    def _extract_and_parse_json(self, raw_output: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        text = raw_output.strip()
        m = _JSON_BLOCK_RE.search(text)
        json_str = m.group(1).strip() if m else text
        try:
            obj = json.loads(json_str)
        except json.JSONDecodeError as exc:
            return None, f"invalid JSON ({exc.msg})"
        if not isinstance(obj, dict):
            return None, "top-level diagnostic payload must be a JSON object"
        return obj, None

    def _validate_schema_and_taxonomy(self, payload: Dict[str, Any]) -> List[str]:
        errors: List[str] = []
        for field_name in _REQUIRED_FIELDS:
            if field_name not in payload:
                errors.append(f"missing required field '{field_name}'")
        if errors:
            return errors

        status = payload["status"]
        if status not in VALID_DIAGNOSTIC_STATUSES:
            errors.append(f"invalid status '{status}'")

        if not isinstance(payload["evidence"], list):
            errors.append("'evidence' must be a list")
        else:
            for idx, item in enumerate(payload["evidence"]):
                if not isinstance(item, dict) or "line_id" not in item or "supports" not in item:
                    errors.append(f"evidence[{idx}] must contain 'line_id' and 'supports'")
                elif not isinstance(item["line_id"], int) or isinstance(item["line_id"], bool):
                    errors.append(f"evidence[{idx}].line_id must be an integer")

        if not isinstance(payload["unknowns"], list):
            errors.append("'unknowns' must be a list")

        if not isinstance(payload["explanation"], str) or not payload["explanation"].strip():
            errors.append("'explanation' must be a non-empty string")

        # Taxonomy validation against active Domain Pack (always allow UNKNOWN)
        use_case = payload["use_case"]
        failure_stage = payload.get("failure_stage")
        error_code = payload.get("error_code")

        if self.pack is not None:
            if use_case != "UNKNOWN" and use_case not in self.pack.valid_use_cases:
                errors.append(f"unknown use_case '{use_case}' for profile '{self.pack.profile_id}'")
            elif use_case in self.pack.use_cases:
                uc_spec = self.pack.use_cases[use_case]
                if failure_stage is not None and failure_stage not in uc_spec.valid_stages:
                    errors.append(f"invalid failure_stage '{failure_stage}' for use_case '{use_case}'")
                if error_code is not None and error_code not in uc_spec.valid_error_codes:
                    errors.append(f"invalid error_code '{error_code}' for use_case '{use_case}'")

        return errors

    def _check_evidence_grounding(
        self,
        *,
        status: str,
        evidence: Sequence[EvidenceItem],
        normalized_events: Sequence[NormalizedEvent],
    ) -> List[str]:
        errors: List[str] = []
        if status in ("SUCCESS", "FAILED") and len(evidence) == 0:
            errors.append(f"status '{status}' requires at least one evidence citation")
            return errors

        if normalized_events:
            events_by_line: Dict[int, Set[str]] = {}
            for ev in normalized_events:
                for lid in ev.source_line_ids:
                    events_by_line.setdefault(lid, set()).add(ev.event)

            known_pack_events = self.pack.valid_events if self.pack is not None else frozenset()
            for item in evidence:
                # If the model cites a canonical pack event name on a line where a different
                # canonical event (or no canonical event) was extracted, reject as ungrounded.
                if item.supports in known_pack_events:
                    line_events = events_by_line.get(item.line_id, set())
                    if item.supports not in line_events:
                        errors.append(
                            f"line {item.line_id} does not support canonical event '{item.supports}'"
                        )
        return errors

    def _find_matching_journey(
        self, use_case: str, journeys: Sequence[JourneyResult]
    ) -> Optional[JourneyResult]:
        if not journeys:
            return None
        for j in journeys:
            if j.use_case == use_case:
                return j
        # If only one authoritative journey exists in the window, compare against it
        if len(journeys) == 1:
            return journeys[0]
        return None

    def _check_state_consistency(
        self,
        *,
        model_status: str,
        model_failure_stage: Optional[str],
        journey: JourneyResult,
    ) -> Optional[str]:
        # Authoritative terminal states cannot be contradicted by the model
        if journey.status == "FAILED" and model_status == "SUCCESS":
            return (
                f"model claimed SUCCESS but authoritative journey '{journey.use_case}' "
                f"is FAILED ({journey.error_code})"
            )
        if journey.status == "SUCCESS" and model_status == "FAILED":
            return (
                f"model claimed FAILED but authoritative journey '{journey.use_case}' "
                f"is SUCCESS"
            )
        if journey.status == "CANCELLED" and model_status == "FAILED":
            return (
                f"model claimed FAILED but authoritative journey '{journey.use_case}' "
                f"was explicitly CANCELLED ({journey.error_code})"
            )
        if (
            journey.status == "FAILED"
            and model_status == "FAILED"
            and journey.failure_stage
            and model_failure_stage
            and model_failure_stage != journey.failure_stage
        ):
            return (
                f"model cited failure_stage '{model_failure_stage}' contradicting "
                f"authoritative failure_stage '{journey.failure_stage}'"
            )
        return None

    def _report_from_journey(
        self,
        *,
        journey: JourneyResult,
        validation_status: str,
        platform_profile: str,
        software_version: Optional[str],
        issues: Sequence[str],
        unmapped_tags: Tuple[str, ...],
    ) -> ValidatedDiagnosticReport:
        mapped_status = "UNKNOWN" if journey.status == "CANCELLED" else journey.status
        unknowns = [
            "Model output disagreed with authoritative deterministic state and was downgraded."
        ]
        if journey.status == "CANCELLED":
            unknowns.append(f"Journey was explicitly cancelled ({journey.error_code}).")
        return ValidatedDiagnosticReport(
            schema_version=self.schema_version,
            platform_profile=platform_profile,
            software_version=software_version,
            use_case=journey.use_case,
            status=mapped_status,
            failure_stage=journey.failure_stage,
            error_code=journey.error_code,
            evidence=journey.evidence,
            explanation=(
                f"Deterministic state engine determined {journey.use_case} status={journey.status}"
                + (f" ({journey.error_code})" if journey.error_code else "")
                + "."
            ),
            root_cause_hypothesis=None,
            unknowns=tuple(unknowns),
            validation=ValidationMetadata(
                status=validation_status,
                authoritative_source="deterministic",
                issues=tuple(issues),
                unmapped_tags=unmapped_tags,
            ),
            confidence=None,
        )

    def _fallback_report(
        self,
        *,
        validation_status: str,
        platform_profile: str,
        software_version: Optional[str],
        deterministic_journeys: Sequence[JourneyResult],
        issues: Sequence[str],
        unmapped_tags: Tuple[str, ...],
        force_unknown_if_no_deterministic: bool = False,
    ) -> ValidatedDiagnosticReport:
        if deterministic_journeys and not force_unknown_if_no_deterministic:
            return self._report_from_journey(
                journey=deterministic_journeys[0],
                validation_status=validation_status,
                platform_profile=platform_profile,
                software_version=software_version,
                issues=issues,
                unmapped_tags=unmapped_tags,
            )
        if deterministic_journeys and validation_status == "DOWNGRADED_TO_UNKNOWN":
            return self._report_from_journey(
                journey=deterministic_journeys[0],
                validation_status="DOWNGRADED_TO_DETERMINISTIC",
                platform_profile=platform_profile,
                software_version=software_version,
                issues=issues,
                unmapped_tags=unmapped_tags,
            )

        return ValidatedDiagnosticReport(
            schema_version=self.schema_version,
            platform_profile=platform_profile,
            software_version=software_version,
            use_case="UNKNOWN",
            status="UNKNOWN",
            failure_stage=None,
            error_code=None,
            evidence=(),
            explanation="Model output failed evidence or schema validation and could not be verified.",
            root_cause_hypothesis=None,
            unknowns=("No verified deterministic journey or grounded evidence was available.",),
            validation=ValidationMetadata(
                status=validation_status,
                authoritative_source="deterministic",
                issues=tuple(issues),
                unmapped_tags=unmapped_tags,
            ),
            confidence=None,
        )
