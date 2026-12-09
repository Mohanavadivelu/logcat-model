"""Event normalizer mapping sanitized Android LogRecords via Domain Pack rules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Set, Tuple

from autolog.data.log_parser import LogRecord
from autolog.diagnostics.event_schema import NormalizedEvent
from autolog.diagnostics.pack_loader import EventRule, ResolvedDomainPack


@dataclass(frozen=True)
class NormalizationOutput:
    events: Tuple[NormalizedEvent, ...]
    unmapped_tags: Tuple[str, ...]


class EventNormalizer:
    """Applies compiled Domain Pack event rules to sanitized LogRecords."""

    def __init__(self, pack: ResolvedDomainPack) -> None:
        self.pack = pack

    def _extract_correlation_and_attrs(
        self, rule: EventRule, rec: LogRecord, groupdict: Dict[str, str | None]
    ) -> Tuple[Dict[str, str], Dict[str, object]]:
        attrs: Dict[str, object] = dict(rule.attributes)
        cleaned: Dict[str, str] = {}
        for k, v in groupdict.items():
            if v is not None and v != "":
                cleaned[k] = v
                attrs[k] = v

        correlation: Dict[str, str] = {}
        for key in rule.correlation_keys:
            if key in cleaned:
                correlation[key] = cleaned[key]
            elif f"{key}2" in cleaned:
                correlation[key] = cleaned[f"{key}2"]
            elif key == "pid" and rec.pid is not None:
                correlation[key] = str(rec.pid)
        return correlation, attrs

    def normalize(self, records: Sequence[LogRecord]) -> NormalizationOutput:
        events: List[NormalizedEvent] = []
        unmapped_tags: Set[str] = set()

        for rec in records:
            matched_any = False
            for rule in self.pack.event_rules:
                if rule.tags and rec.tag not in rule.tags:
                    continue
                if rule.levels and rec.level not in rule.levels:
                    continue
                m = rule.regex.search(rec.message)
                if not m:
                    continue
                matched_any = True
                correlation, attrs = self._extract_correlation_and_attrs(rule, rec, m.groupdict())
                events.append(
                    NormalizedEvent(
                        event=rule.event,
                        domain=rule.domain,
                        category=rule.category,
                        timestamp_ms=rec.timestamp_ms,
                        source_line_ids=(rec.line_id,),
                        tag=rec.tag,
                        rule_id=rule.rule_id,
                        pack_id=rule.pack_id,
                        correlation=correlation,
                        attributes=attrs,
                        authority=rec.authority,
                        schema_version=self.pack.schema_version,
                    )
                )
                break  # First matching rule in pack precedence wins per line

            if not matched_any and rec.tag != "UNPARSED":
                unmapped_tags.add(rec.tag)

        return NormalizationOutput(
            events=tuple(events),
            unmapped_tags=tuple(sorted(unmapped_tags)),
        )
