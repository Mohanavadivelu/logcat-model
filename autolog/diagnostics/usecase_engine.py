"""Deterministic Journey Correlation & State Engine driven by Domain Pack state machines."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from autolog.diagnostics.event_schema import EvidenceItem, JourneyResult, NormalizedEvent
from autolog.diagnostics.pack_loader import ResolvedDomainPack, UseCaseSpec


_UNKEYED = "__default__"


@dataclass
class _ActiveJourney:
    spec: UseCaseSpec
    correlation_id: str
    start_ms: int
    last_event_ms: int
    events: List[NormalizedEvent] = field(default_factory=list)
    stages_reached: List[str] = field(default_factory=list)
    stage_timestamps: Dict[str, int] = field(default_factory=dict)
    status: str = "IN_PROGRESS"
    failure_stage: Optional[str] = None
    error_code: Optional[str] = None
    guarded_reason: Optional[str] = None


class JourneyEngine:
    """Correlates normalized events into deterministic journeys and evaluates outcomes."""

    def __init__(self, pack: ResolvedDomainPack) -> None:
        self.pack = pack

    def evaluate(
        self,
        events: Sequence[NormalizedEvent],
        *,
        window_end_ms: Optional[int] = None,
    ) -> List[JourneyResult]:
        if not events:
            return []

        effective_end_ms = (
            window_end_ms
            if window_end_ms is not None
            else max(ev.timestamp_ms for ev in events)
        )
        results: List[JourneyResult] = []

        for spec in self.pack.use_cases.values():
            results.extend(self._evaluate_use_case(spec, events, effective_end_ms))

        results.sort(key=lambda r: (r.start_ms, r.use_case, r.correlation_id))
        return results

    def _evaluate_use_case(
        self,
        spec: UseCaseSpec,
        events: Sequence[NormalizedEvent],
        window_end_ms: int,
    ) -> List[JourneyResult]:
        relevant_event_names = self._collect_relevant_events(spec)
        relevant = [ev for ev in events if ev.event in relevant_event_names]
        if not relevant:
            return []

        guard_map = {g.event: g.reason for g in spec.negative_guards}
        failure_map = {f.event: f for f in spec.failure_events}
        cancel_map = {c.event: c for c in spec.cancellation_events}
        stage_by_event: Dict[str, str] = {}
        for st in spec.stages:
            for ev_name in st.events:
                stage_by_event[ev_name] = st.name

        guarded_entities: Dict[str, str] = {}
        unkeyed_precursors: List[NormalizedEvent] = []
        active: Dict[str, _ActiveJourney] = {}

        for ev in relevant:
            corr_val = ev.correlation.get(spec.correlation_key)

            # Negative guard tracking (suppresses false-positive journey triggers)
            if ev.event in guard_map:
                reason = guard_map[ev.event]
                guard_key = corr_val or _UNKEYED
                guarded_entities[guard_key] = reason
                if guard_key in active and active[guard_key].status == "IN_PROGRESS":
                    active[guard_key].guarded_reason = reason
                continue

            # If entity is explicitly guarded by a confounder (e.g., auto-reconnect), skip unless
            # a separate non-guarded entity starts
            if corr_val and corr_val in guarded_entities:
                continue
            if not corr_val and _UNKEYED in guarded_entities and ev.event not in spec.start_events:
                continue

            # Handle unkeyed precursor start/stage events (e.g., BT_DISCOVERY_STARTED before MAC appears)
            if not corr_val:
                if ev.event in spec.start_events and _UNKEYED not in active and not active:
                    unkeyed_precursors.append(ev)
                    continue
                # Route unkeyed failure/success/stage to single active journey or create __default__
                if len(active) == 1:
                    target = next(iter(active.values()))
                elif _UNKEYED in active:
                    target = active[_UNKEYED]
                elif unkeyed_precursors or ev.event in spec.start_events:
                    seed = unkeyed_precursors[0] if unkeyed_precursors else ev
                    target = _ActiveJourney(
                        spec=spec,
                        correlation_id=_UNKEYED,
                        start_ms=seed.timestamp_ms,
                        last_event_ms=seed.timestamp_ms,
                    )
                    for pre in unkeyed_precursors:
                        self._record_event(target, pre, stage_by_event, failure_map, cancel_map)
                    unkeyed_precursors.clear()
                    active[_UNKEYED] = target
                else:
                    continue
                self._record_event(target, ev, stage_by_event, failure_map, cancel_map)
                continue

            # Keyed event
            if corr_val not in active:
                # Can open a journey if this is a start event, or if we have an unkeyed start precursor
                if ev.event in spec.start_events or unkeyed_precursors:
                    seed_ts = (
                        unkeyed_precursors[0].timestamp_ms
                        if unkeyed_precursors
                        else ev.timestamp_ms
                    )
                    journey = _ActiveJourney(
                        spec=spec,
                        correlation_id=corr_val,
                        start_ms=seed_ts,
                        last_event_ms=seed_ts,
                    )
                    for pre in unkeyed_precursors:
                        self._record_event(journey, pre, stage_by_event, failure_map, cancel_map)
                    active[corr_val] = journey
                else:
                    continue

            self._record_event(active[corr_val], ev, stage_by_event, failure_map, cancel_map)

        # If unkeyed precursors were never promoted to a keyed device (e.g., discovery started & window ended)
        if unkeyed_precursors and not active:
            if _UNKEYED not in guarded_entities:
                seed = unkeyed_precursors[0]
                journey = _ActiveJourney(
                    spec=spec,
                    correlation_id=_UNKEYED,
                    start_ms=seed.timestamp_ms,
                    last_event_ms=seed.timestamp_ms,
                )
                for pre in unkeyed_precursors:
                    self._record_event(journey, pre, stage_by_event, failure_map, cancel_map)
                active[_UNKEYED] = journey

        # Finalize timeouts for IN_PROGRESS journeys using explicit timeout rules ONLY
        outputs: List[JourneyResult] = []
        for journey in active.values():
            if journey.guarded_reason is not None:
                continue
            if journey.status == "IN_PROGRESS":
                self._apply_timeout_rules(journey, window_end_ms)
            outputs.append(self._to_result(journey))
        return outputs

    def _collect_relevant_events(self, spec: UseCaseSpec) -> Set[str]:
        names: Set[str] = set(spec.start_events)
        names.update(spec.success_events)
        for st in spec.stages:
            names.update(st.events)
        for f in spec.failure_events:
            names.add(f.event)
        for c in spec.cancellation_events:
            names.add(c.event)
        for g in spec.negative_guards:
            names.add(g.event)
        return names

    def _record_event(
        self,
        journey: _ActiveJourney,
        ev: NormalizedEvent,
        stage_by_event: Dict[str, str],
        failure_map: Dict[str, object],
        cancel_map: Dict[str, object],
    ) -> None:
        journey.events.append(ev)
        journey.last_event_ms = max(journey.last_event_ms, ev.timestamp_ms)

        stage_name = stage_by_event.get(ev.event)
        if stage_name and stage_name not in journey.stage_timestamps:
            journey.stages_reached.append(stage_name)
            journey.stage_timestamps[stage_name] = ev.timestamp_ms

        if journey.status != "IN_PROGRESS":
            return

        if ev.event in failure_map:
            f_spec = failure_map[ev.event]
            journey.status = "FAILED"
            journey.failure_stage = f_spec.failure_stage  # type: ignore[attr-defined]
            journey.error_code = f_spec.error_code  # type: ignore[attr-defined]
        elif ev.event in cancel_map:
            c_spec = cancel_map[ev.event]
            journey.status = "CANCELLED"
            journey.failure_stage = None
            journey.error_code = c_spec.error_code  # type: ignore[attr-defined]
        elif ev.event in journey.spec.success_events:
            journey.status = "SUCCESS"
            journey.failure_stage = None
            journey.error_code = None

    def _apply_timeout_rules(self, journey: _ActiveJourney, window_end_ms: int) -> None:
        for rule in journey.spec.timeout_rules:
            if rule.require_stage_entered and rule.stage not in journey.stage_timestamps:
                continue
            ref_ms = journey.stage_timestamps.get(rule.stage, journey.start_ms)
            # Only trigger timeout if the observed log window actually extends beyond the timeout threshold
            if (window_end_ms - ref_ms) >= rule.after_ms:
                journey.status = "FAILED"
                journey.failure_stage = rule.stage
                journey.error_code = rule.error_code
                return

    def _to_result(self, journey: _ActiveJourney) -> JourneyResult:
        evidence: List[EvidenceItem] = []
        seen: Set[Tuple[int, str]] = set()
        for ev in journey.events:
            for lid in ev.source_line_ids:
                key = (lid, ev.event)
                if key not in seen:
                    seen.add(key)
                    evidence.append(EvidenceItem(line_id=lid, supports=ev.event))

        return JourneyResult(
            use_case=journey.spec.use_case_id,
            domain=journey.spec.domain,
            correlation_id=journey.correlation_id,
            status=journey.status,
            failure_stage=journey.failure_stage,
            error_code=journey.error_code,
            stages_reached=tuple(journey.stages_reached),
            evidence=tuple(evidence),
            events=tuple(journey.events),
            start_ms=journey.start_ms,
            end_ms=journey.last_event_ms,
            guarded_reason=journey.guarded_reason,
        )
