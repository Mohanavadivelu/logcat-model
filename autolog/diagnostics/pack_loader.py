"""Layered YAML Domain Pack loader for cross-platform Android diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any, Dict, FrozenSet, List, Optional, Pattern, Sequence, Set, Tuple
import yaml


DEFAULT_PACKS_DIR = Path(__file__).resolve().parent.parent.parent / "packs"


@dataclass(frozen=True)
class EventRule:
    rule_id: str
    event: str
    domain: str
    category: str
    pack_id: str
    tags: FrozenSet[str]
    levels: FrozenSet[str]
    regex: Pattern[str]
    correlation_keys: Tuple[str, ...]
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StageSpec:
    name: str
    events: Tuple[str, ...]
    optional: bool = False
    max_duration_ms: Optional[int] = None


@dataclass(frozen=True)
class FailureSpec:
    event: str
    failure_stage: str
    error_code: str


@dataclass(frozen=True)
class CancellationSpec:
    event: str
    error_code: str


@dataclass(frozen=True)
class TimeoutSpec:
    stage: str
    after_ms: int
    error_code: str
    require_stage_entered: bool = False


@dataclass(frozen=True)
class NegativeGuardSpec:
    event: str
    reason: str


@dataclass(frozen=True)
class UseCaseSpec:
    use_case_id: str
    domain: str
    correlation_key: str
    pack_id: str
    start_events: Tuple[str, ...]
    stages: Tuple[StageSpec, ...]
    success_events: Tuple[str, ...]
    failure_events: Tuple[FailureSpec, ...]
    cancellation_events: Tuple[CancellationSpec, ...]
    timeout_rules: Tuple[TimeoutSpec, ...]
    negative_guards: Tuple[NegativeGuardSpec, ...]

    @property
    def valid_stages(self) -> FrozenSet[str]:
        stages = {s.name for s in self.stages}
        stages.update(f.failure_stage for f in self.failure_events)
        stages.update(t.stage for t in self.timeout_rules)
        return frozenset(stages)

    @property
    def valid_error_codes(self) -> FrozenSet[str]:
        codes = {f.error_code for f in self.failure_events}
        codes.update(c.error_code for c in self.cancellation_events)
        codes.update(t.error_code for t in self.timeout_rules)
        return frozenset(codes)


@dataclass(frozen=True)
class ResolvedDomainPack:
    """Merged Domain Pack composed from android-core + form-factor + optional OEM adapter."""

    profile_id: str
    pack_chain: Tuple[str, ...]
    schema_version: str
    event_rules: Tuple[EventRule, ...]
    use_cases: Dict[str, UseCaseSpec]

    @property
    def valid_use_cases(self) -> FrozenSet[str]:
        return frozenset(self.use_cases.keys())

    @property
    def valid_events(self) -> FrozenSet[str]:
        return frozenset(r.event for r in self.event_rules)

    @property
    def valid_error_codes(self) -> FrozenSet[str]:
        codes: Set[str] = set()
        for uc in self.use_cases.values():
            codes.update(uc.valid_error_codes)
        return frozenset(codes)


def _find_pack_dir(pack_id: str, packs_dir: Path) -> Path:
    direct = packs_dir / pack_id
    if direct.is_dir() and (direct / "pack.yaml").is_file():
        return direct
    oem_path = packs_dir / "oem-adapters" / pack_id
    if oem_path.is_dir() and (oem_path / "pack.yaml").is_file():
        return oem_path
    raise FileNotFoundError(f"Domain pack '{pack_id}' not found under {packs_dir}")


def _resolve_pack_order(pack_ids: Sequence[str], packs_dir: Path) -> List[Tuple[str, Path, Dict[str, Any]]]:
    visited: Set[str] = set()
    visiting: Set[str] = set()
    ordered: List[Tuple[str, Path, Dict[str, Any]]] = []

    def dfs(pid: str) -> None:
        if pid in visited:
            return
        if pid in visiting:
            raise ValueError(f"Cyclic pack inheritance detected involving '{pid}'")
        visiting.add(pid)
        pdir = _find_pack_dir(pid, packs_dir)
        manifest = yaml.safe_load((pdir / "pack.yaml").read_text(encoding="utf-8")) or {}
        for parent in manifest.get("extends", []) or []:
            dfs(parent)
        visiting.remove(pid)
        visited.add(pid)
        ordered.append((pid, pdir, manifest))

    for pid in pack_ids:
        dfs(pid)
    return ordered


def _parse_event_rule(raw: Dict[str, Any], pack_id: str) -> EventRule:
    match_cfg = raw.get("match", {})
    return EventRule(
        rule_id=raw["rule_id"],
        event=raw["event"],
        domain=raw["domain"],
        category=raw.get("category", "transition"),
        pack_id=pack_id,
        tags=frozenset(match_cfg.get("tags", [])),
        levels=frozenset(match_cfg.get("levels", [])),
        regex=re.compile(match_cfg["regex"]),
        correlation_keys=tuple(raw.get("correlation_keys", [])),
        attributes=dict(raw.get("attributes", {})),
    )


def _parse_use_case(raw: Dict[str, Any], pack_id: str) -> UseCaseSpec:
    return UseCaseSpec(
        use_case_id=raw["use_case_id"],
        domain=raw["domain"],
        correlation_key=raw["correlation_key"],
        pack_id=pack_id,
        start_events=tuple(raw.get("start_events", [])),
        stages=tuple(
            StageSpec(
                name=s["name"],
                events=tuple(s.get("events", [])),
                optional=bool(s.get("optional", False)),
                max_duration_ms=s.get("max_duration_ms"),
            )
            for s in raw.get("stages", [])
        ),
        success_events=tuple(raw.get("success_events", [])),
        failure_events=tuple(
            FailureSpec(
                event=f["event"],
                failure_stage=f["failure_stage"],
                error_code=f["error_code"],
            )
            for f in raw.get("failure_events", [])
        ),
        cancellation_events=tuple(
            CancellationSpec(event=c["event"], error_code=c["error_code"])
            for c in raw.get("cancellation_events", [])
        ),
        timeout_rules=tuple(
            TimeoutSpec(
                stage=t["stage"],
                after_ms=int(t["after_ms"]),
                error_code=t["error_code"],
                require_stage_entered=bool(t.get("require_stage_entered", False)),
            )
            for t in raw.get("timeout_rules", [])
        ),
        negative_guards=tuple(
            NegativeGuardSpec(event=g["event"], reason=g["reason"])
            for g in raw.get("negative_guards", [])
        ),
    )


def load_domain_pack(
    pack_id: str,
    *,
    oem_adapter: Optional[str] = None,
    packs_dir: Optional[Path] = None,
) -> ResolvedDomainPack:
    """Load and compose a Domain Pack chain (e.g., android-core -> android-phone -> oem-adapter)."""
    root = packs_dir or DEFAULT_PACKS_DIR
    requested = [pack_id] + ([oem_adapter] if oem_adapter else [])
    chain = _resolve_pack_order(requested, root)

    event_rules_by_id: Dict[str, EventRule] = {}
    use_cases_by_id: Dict[str, UseCaseSpec] = {}
    schema_version = "1.0"

    for pid, pdir, manifest in chain:
        schema_version = str(manifest.get("schema_version", schema_version))

        events_file = pdir / "events.yaml"
        if events_file.is_file():
            raw_events = yaml.safe_load(events_file.read_text(encoding="utf-8")) or {}
            for item in raw_events.get("events", []) or []:
                rid = item["rule_id"]
                if rid in event_rules_by_id and not item.get("override", False):
                    raise ValueError(
                        f"Duplicate event rule_id '{rid}' in pack '{pid}' without override: true"
                    )
                event_rules_by_id[rid] = _parse_event_rule(item, pid)

        use_cases_file = pdir / "use_cases.yaml"
        if use_cases_file.is_file():
            raw_ucs = yaml.safe_load(use_cases_file.read_text(encoding="utf-8")) or {}
            for item in raw_ucs.get("use_cases", []) or []:
                ucid = item["use_case_id"]
                if ucid in use_cases_by_id and not item.get("override", False):
                    raise ValueError(
                        f"Duplicate use_case_id '{ucid}' in pack '{pid}' without override: true"
                    )
                use_cases_by_id[ucid] = _parse_use_case(item, pid)

    profile_name = f"{pack_id}+{oem_adapter}" if oem_adapter else pack_id
    return ResolvedDomainPack(
        profile_id=profile_name,
        pack_chain=tuple(pid for pid, _, _ in chain),
        schema_version=schema_version,
        event_rules=tuple(event_rules_by_id.values()),
        use_cases=use_cases_by_id,
    )
