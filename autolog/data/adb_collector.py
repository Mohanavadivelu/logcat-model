"""Automated ADB dataset collector for generating real, sanitized Android JSONL datasets."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from autolog.data.dataset_builder import DiagnosticSample, save_jsonl_samples
from autolog.data.deduplication import deduplicate_samples, group_aware_split
from autolog.data.log_parser import LogRecord
from autolog.data.sanitizer import scan_for_pii
from autolog.inference.cli import discover_adb
from autolog.inference.diagnostic_pipeline import HybridDiagnosticPipeline


@dataclass(frozen=True)
class ScenarioSpec:
    """Automated device scenario executed over ADB to capture authentic Android logs."""

    name: str
    kind: str  # app_cold_start_success | app_start_rejected | app_runtime_crash | app_cold_start_incomplete | wifi_reconnect_success | idle_confounder
    description: str
    package: Optional[str] = None
    activity: Optional[str] = None
    wait_sec: float = 1.5


DEFAULT_PHONE_SCENARIOS: Tuple[ScenarioSpec, ...] = (
    ScenarioSpec(
        name="settings_cold_start_ok",
        kind="app_cold_start_success",
        description="Cold-start Android Settings app",
        package="com.android.settings",
        activity="com.android.settings/.Settings",
        wait_sec=1.5,
    ),
    ScenarioSpec(
        name="contacts_cold_start_ok",
        kind="app_cold_start_success",
        description="Cold-start Contacts app",
        package="com.android.contacts",
        activity="com.android.contacts/com.android.contacts.activities.PeopleActivity",
        wait_sec=1.5,
    ),
    ScenarioSpec(
        name="calendar_cold_start_ok",
        kind="app_cold_start_success",
        description="Cold-start Calendar app",
        package="com.android.calendar",
        activity="com.android.calendar/com.android.calendar.AllInOneActivity",
        wait_sec=1.5,
    ),
    ScenarioSpec(
        name="dialer_cold_start_ok",
        kind="app_cold_start_success",
        description="Cold-start Dialer app",
        package="com.android.dialer",
        activity="com.android.dialer/.extensions.GoogleDialtactsActivity",
        wait_sec=1.5,
    ),
    ScenarioSpec(
        name="settings_invalid_activity_fail",
        kind="app_start_rejected",
        description="Attempt to launch non-existent Settings activity (result code=-92)",
        package="com.android.settings",
        activity="com.android.settings/.NonExistentDiagnosticActivity",
        wait_sec=0.5,
    ),
    ScenarioSpec(
        name="contacts_invalid_activity_fail",
        kind="app_start_rejected",
        description="Attempt to launch non-existent Contacts activity (result code=-92)",
        package="com.android.contacts",
        activity="com.android.contacts/.NonExistentDiagnosticActivity",
        wait_sec=0.5,
    ),
    ScenarioSpec(
        name="settings_runtime_crash_fail",
        kind="app_runtime_crash",
        description="Trigger controlled fatal runtime crash in running Settings process",
        package="com.android.settings",
        activity="com.android.settings/.Settings",
        wait_sec=1.2,
    ),
    ScenarioSpec(
        name="contacts_runtime_crash_fail",
        kind="app_runtime_crash",
        description="Trigger controlled fatal runtime crash in running Contacts process",
        package="com.android.contacts",
        activity="com.android.contacts/com.android.contacts.activities.PeopleActivity",
        wait_sec=1.2,
    ),
    ScenarioSpec(
        name="settings_cold_start_incomplete",
        kind="app_cold_start_incomplete",
        description="Capture truncated cold-start window before first frame renders",
        package="com.android.settings",
        activity="com.android.settings/.Settings",
        wait_sec=0.15,
    ),
    ScenarioSpec(
        name="wifi_reconnect_ok",
        kind="wifi_reconnect_success",
        description="Disable and re-enable Wi-Fi to capture authentic reconnection logs",
        wait_sec=4.5,
    ),
    ScenarioSpec(
        name="home_idle_confounder",
        kind="idle_confounder",
        description="Capture idle background Android system chatter (no user journey)",
        wait_sec=1.5,
    ),
)


def _adb_run(
    adb_bin: str,
    args: Sequence[str],
    *,
    serial: Optional[str] = None,
    check: bool = False,
) -> subprocess.CompletedProcess[str]:
    cmd = [adb_bin]
    if serial:
        cmd.extend(["-s", serial])
    cmd.extend(args)
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=check,
    )


def select_diagnostic_window_lines(
    records: Sequence[LogRecord],
    anchor_line_ids: Set[int],
    *,
    max_lines: int = 40,
    context_radius: int = 2,
) -> List[LogRecord]:
    """Prune verbose raw Logcat to a token-efficient window keeping all evidence & nearby context."""
    if len(records) <= max_lines:
        return list(records)

    selected_indices: Set[int] = set()
    # 1. Always keep anchor/evidence lines and immediate surrounding context
    for idx, rec in enumerate(records):
        if rec.line_id in anchor_line_ids:
            for offset in range(-context_radius, context_radius + 1):
                pos = idx + offset
                if 0 <= pos < len(records):
                    selected_indices.add(pos)

    # 2. Add Error/Fatal lines if budget remains
    for idx, rec in enumerate(records):
        if len(selected_indices) >= max_lines:
            break
        if rec.level in ("E", "F"):
            selected_indices.add(idx)

    # 3. If still under budget (e.g., idle confounder), sample evenly across the trace
    if len(selected_indices) < max_lines:
        remaining = max_lines - len(selected_indices)
        candidates = [i for i in range(len(records)) if i not in selected_indices]
        if candidates:
            step = max(1, len(candidates) // max(1, remaining))
            for idx in candidates[::step][:remaining]:
                selected_indices.add(idx)

    # Ensure every anchor line survives even if anchors + context exceeded max_lines
    ordered = sorted(selected_indices)
    if len(ordered) > max_lines:
        must_keep = [i for i in ordered if records[i].line_id in anchor_line_ids]
        extras = [i for i in ordered if records[i].line_id not in anchor_line_ids]
        budget = max(0, max_lines - len(must_keep))
        ordered = sorted(must_keep + extras[:budget])

    return [records[i] for i in ordered]


def _execute_scenario(
    adb_bin: str,
    scenario: ScenarioSpec,
    *,
    serial: Optional[str] = None,
) -> List[str]:
    kind = scenario.kind

    if kind == "app_cold_start_success":
        assert scenario.package and scenario.activity
        _adb_run(adb_bin, ["shell", "am", "force-stop", scenario.package], serial=serial)
        _adb_run(adb_bin, ["logcat", "-c"], serial=serial)
        _adb_run(adb_bin, ["shell", "am", "start", "-W", "-n", scenario.activity], serial=serial)
        time.sleep(scenario.wait_sec)
        return _adb_run(adb_bin, ["logcat", "-d", "-v", "threadtime"], serial=serial).stdout.splitlines()

    if kind == "app_start_rejected":
        assert scenario.activity
        _adb_run(adb_bin, ["logcat", "-c"], serial=serial)
        _adb_run(adb_bin, ["shell", "am", "start", "-n", scenario.activity], serial=serial)
        time.sleep(scenario.wait_sec)
        return _adb_run(adb_bin, ["logcat", "-d", "-v", "threadtime"], serial=serial).stdout.splitlines()

    if kind == "app_runtime_crash":
        assert scenario.package and scenario.activity
        _adb_run(adb_bin, ["shell", "am", "force-stop", scenario.package], serial=serial)
        _adb_run(adb_bin, ["shell", "am", "start", "-W", "-n", scenario.activity], serial=serial)
        time.sleep(0.5)
        _adb_run(adb_bin, ["logcat", "-c"], serial=serial)
        _adb_run(adb_bin, ["shell", "am", "crash", scenario.package], serial=serial)
        time.sleep(scenario.wait_sec)
        return _adb_run(adb_bin, ["logcat", "-d", "-v", "threadtime"], serial=serial).stdout.splitlines()

    if kind == "app_cold_start_incomplete":
        assert scenario.package and scenario.activity
        _adb_run(adb_bin, ["shell", "am", "force-stop", scenario.package], serial=serial)
        _adb_run(adb_bin, ["logcat", "-c"], serial=serial)
        # Non-blocking start (no -W) + short sleep captures start before Displayed
        _adb_run(adb_bin, ["shell", "am", "start", "-n", scenario.activity], serial=serial)
        time.sleep(scenario.wait_sec)
        lines = _adb_run(adb_bin, ["logcat", "-d", "-v", "threadtime"], serial=serial).stdout.splitlines()
        # Trim at first Displayed if device rendered faster than wait_sec
        trimmed: List[str] = []
        for line in lines:
            if f"Displayed {scenario.package}/" in line:
                break
            trimmed.append(line)
        return trimmed

    if kind == "wifi_reconnect_success":
        _adb_run(adb_bin, ["shell", "cmd", "wifi", "set-wifi-enabled", "disabled"], serial=serial)
        time.sleep(1.5)
        _adb_run(adb_bin, ["logcat", "-c"], serial=serial)
        _adb_run(adb_bin, ["shell", "cmd", "wifi", "set-wifi-enabled", "enabled"], serial=serial)
        time.sleep(scenario.wait_sec)
        return _adb_run(adb_bin, ["logcat", "-d", "-v", "threadtime"], serial=serial).stdout.splitlines()

    if kind == "idle_confounder":
        _adb_run(adb_bin, ["shell", "input", "keyevent", "KEYCODE_HOME"], serial=serial)
        time.sleep(0.8)
        _adb_run(adb_bin, ["logcat", "-c"], serial=serial)
        time.sleep(scenario.wait_sec)
        return _adb_run(adb_bin, ["logcat", "-d", "-v", "threadtime"], serial=serial).stdout.splitlines()

    raise ValueError(f"Unsupported scenario kind: {kind}")


def build_sample_from_capture(
    raw_lines: Sequence[str],
    *,
    pipeline: HybridDiagnosticPipeline,
    sample_id: str,
    session_id: str,
    scenario_name: str,
    android_api: int,
    software_version: str,
    device_group: str,
    input_mode: str = "mixed",
    max_lines: int = 40,
) -> Tuple[DiagnosticSample, int]:
    """Run deterministic pipeline + PII leak scan + window pruning to emit a clean DiagnosticSample."""
    analysis = pipeline.analyze_lines(
        raw_lines,
        android_api=android_api,
        software_version=software_version,
        start_line_id=1,
    )
    pii_leaks = sum(1 for r in analysis.sanitized_logs if scan_for_pii(r.message))
    if pii_leaks > 0:
        raise RuntimeError(f"PII leak detected ({pii_leaks} lines) in capture '{sample_id}'")

    rep = analysis.report
    anchor_ids: Set[int] = {e.line_id for e in rep.evidence}
    for ev in analysis.normalization.events:
        anchor_ids.update(ev.source_line_ids)

    pruned_logs = select_diagnostic_window_lines(
        analysis.sanitized_logs, anchor_ids, max_lines=max_lines
    )
    kept_ids = {r.line_id for r in pruned_logs}
    kept_events = [
        {
            "event": ev.event,
            "timestamp_ms": ev.timestamp_ms,
            "source_line_ids": list(ev.source_line_ids),
        }
        for ev in analysis.normalization.events
        if all(lid in kept_ids for lid in ev.source_line_ids)
    ]

    expected_output: Dict[str, Any] = {
        "use_case": rep.use_case,
        "status": rep.status,
        "failure_stage": rep.failure_stage,
        "error_code": rep.error_code,
        "evidence": [e.to_dict() for e in rep.evidence if e.line_id in kept_ids],
        "explanation": rep.explanation,
        "root_cause_hypothesis": rep.root_cause_hypothesis,
        "unknowns": list(rep.unknowns),
    }

    domain = analysis.journeys[0].domain if analysis.journeys else "SYSTEM"
    sample = DiagnosticSample(
        sample_id=sample_id,
        platform_profile=pipeline.platform_profile,
        android_api=android_api,
        software_version=software_version,
        domain=domain,
        input_mode=input_mode,
        provenance={
            "source": "adb_automated_collector",
            "scenario": scenario_name,
            "device_group": device_group,
            "session_id": session_id,
            "reviewer": "deterministic_auto_verified",
        },
        input_logs=[
            {
                "line_id": r.line_id,
                "timestamp_ms": r.timestamp_ms,
                "level": r.level,
                "tag": r.tag,
                "message": r.message,
            }
            for r in pruned_logs
        ],
        normalized_events=kept_events if input_mode != "raw" else [],
        expected_output=expected_output,
    )
    return sample, len(analysis.sanitized_logs)


def discover_launchable_activities(
    adb_bin: str,
    *,
    serial: Optional[str] = None,
    max_apps: int = 4,
) -> List[Tuple[str, str]]:
    """Dynamically query installed launcher activities on any Android phone or AAOS device."""
    proc = _adb_run(
        adb_bin,
        [
            "shell",
            "cmd",
            "package",
            "query-activities",
            "-a",
            "android.intent.action.MAIN",
            "-c",
            "android.intent.category.LAUNCHER",
            "--brief",
        ],
        serial=serial,
    )
    found: List[Tuple[str, str]] = []
    seen_pkgs: Set[str] = set()
    # Prefer deterministic, fast system/first-party apps first (Settings, Contacts, Calendar, Dialer, Clock)
    preferred_keywords = ("settings", "contacts", "calendar", "dialer", "deskclock", "messaging")
    all_candidates: List[Tuple[str, str]] = []

    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if "/" not in line or " " in line:
            continue
        pkg, _ = line.split("/", 1)
        if not pkg or "." not in pkg or pkg in seen_pkgs:
            continue
        seen_pkgs.add(pkg)
        all_candidates.append((pkg, line))

    for kw in preferred_keywords:
        for pkg, comp in all_candidates:
            if kw in pkg.lower() and (pkg, comp) not in found:
                found.append((pkg, comp))
                if len(found) >= max_apps:
                    return found

    for item in all_candidates:
        if item not in found:
            found.append(item)
            if len(found) >= max_apps:
                break
    return found


def build_dynamic_scenarios(
    adb_bin: str,
    *,
    serial: Optional[str] = None,
    max_apps: int = 4,
    include_wifi: bool = True,
) -> List[ScenarioSpec]:
    """Build a balanced 5-archetype scenario suite tailored to the connected Android device."""
    apps = discover_launchable_activities(adb_bin, serial=serial, max_apps=max_apps)
    if not apps:
        apps = [("com.android.settings", "com.android.settings/.Settings")]

    scenarios: List[ScenarioSpec] = []
    for pkg, comp in apps:
        short = pkg.split(".")[-1]
        scenarios.append(
            ScenarioSpec(
                name=f"{short}_cold_start_ok",
                kind="app_cold_start_success",
                description=f"Cold-start {pkg}",
                package=pkg,
                activity=comp,
                wait_sec=1.5,
            )
        )

    # Rejected activity failures (up to 2 apps)
    for pkg, _ in apps[:2]:
        short = pkg.split(".")[-1]
        scenarios.append(
            ScenarioSpec(
                name=f"{short}_invalid_activity_fail",
                kind="app_start_rejected",
                description=f"Invalid activity launch for {pkg}",
                package=pkg,
                activity=f"{pkg}/.NonExistentDiagnosticActivity",
                wait_sec=0.5,
            )
        )

    # Controlled runtime crashes (up to 2 apps)
    for pkg, comp in apps[:2]:
        short = pkg.split(".")[-1]
        scenarios.append(
            ScenarioSpec(
                name=f"{short}_runtime_crash_fail",
                kind="app_runtime_crash",
                description=f"Controlled fatal crash in running {pkg}",
                package=pkg,
                activity=comp,
                wait_sec=1.2,
            )
        )

    # Incomplete cold-start window
    pkg0, comp0 = apps[0]
    short0 = pkg0.split(".")[-1]
    scenarios.append(
        ScenarioSpec(
            name=f"{short0}_cold_start_incomplete",
            kind="app_cold_start_incomplete",
            description=f"Truncated cold-start window for {pkg0}",
            package=pkg0,
            activity=comp0,
            wait_sec=0.15,
        )
    )

    if include_wifi:
        scenarios.append(
            ScenarioSpec(
                name="wifi_reconnect_ok",
                kind="wifi_reconnect_success",
                description="Disable and re-enable Wi-Fi to capture authentic reconnection",
                wait_sec=4.5,
            )
        )

    scenarios.append(
        ScenarioSpec(
            name="home_idle_confounder",
            kind="idle_confounder",
            description="Idle background Android system chatter (no user journey)",
            wait_sec=1.5,
        )
    )
    return scenarios


def collect_adb_dataset(
    *,
    profile: str = "android-phone",
    output_dir: str = "data/processed/adb_dataset",
    scenarios: Optional[Sequence[ScenarioSpec]] = None,
    repeats: int = 1,
    input_modes: Sequence[str] = ("mixed", "raw"),
    max_lines_per_sample: int = 40,
    serial: Optional[str] = None,
    adb_path: Optional[str] = None,
    save_raw_sanitized: bool = False,
) -> Dict[str, Any]:
    """Execute scenarios on a live Android device/emulator and write leak-free JSONL splits."""
    adb_bin = discover_adb(adb_path)
    active_scenarios = (
        list(scenarios)
        if scenarios is not None
        else build_dynamic_scenarios(adb_bin, serial=serial, max_apps=4, include_wifi=True)
    )
    sdk_str = _adb_run(adb_bin, ["shell", "getprop", "ro.build.version.sdk"], serial=serial).stdout.strip()
    build_id = _adb_run(adb_bin, ["shell", "getprop", "ro.build.display.id"], serial=serial).stdout.strip() or "unknown"
    model_name = _adb_run(adb_bin, ["shell", "getprop", "ro.product.model"], serial=serial).stdout.strip() or "android_device"
    android_api = int(sdk_str) if sdk_str.isdigit() else 34

    pipeline = HybridDiagnosticPipeline.from_profile(profile)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    collected: List[DiagnosticSample] = []
    capture_log: List[Dict[str, Any]] = []

    for rep_idx in range(repeats):
        for sc_idx, scenario in enumerate(active_scenarios):
            session_id = f"{model_name}_{scenario.name}_r{rep_idx}_{int(time.time())}_{sc_idx}"
            raw_lines = _execute_scenario(adb_bin, scenario, serial=serial)

            for mode in input_modes:
                sample_id = f"ADB_{scenario.name.upper()}_R{rep_idx}_{mode.upper()}"
                sample, total_lines = build_sample_from_capture(
                    raw_lines,
                    pipeline=pipeline,
                    sample_id=sample_id,
                    session_id=session_id,
                    scenario_name=scenario.name,
                    android_api=android_api,
                    software_version=build_id,
                    device_group=model_name,
                    input_mode=mode,
                    max_lines=max_lines_per_sample,
                )
                collected.append(sample)

                if mode == input_modes[0]:
                    capture_log.append(
                        {
                            "scenario": scenario.name,
                            "session_id": session_id,
                            "captured_lines": total_lines,
                            "kept_lines": len(sample.input_logs),
                            "use_case": sample.expected_output["use_case"],
                            "status": sample.expected_output["status"],
                            "error_code": sample.expected_output["error_code"],
                        }
                    )
                    if save_raw_sanitized:
                        raw_out = out_root / "captures" / f"{session_id}.log"
                        raw_out.parent.mkdir(parents=True, exist_ok=True)
                        raw_out.write_text(
                            "\n".join(
                                f"L{r['line_id']} [+{r['timestamp_ms']}ms] {r['level']} {r['tag']}: {r['message']}"
                                for r in sample.input_logs
                            ),
                            encoding="utf-8",
                        )

    unique_dicts, dupes_removed = deduplicate_samples([s.to_dict() for s in collected])
    save_jsonl_samples(unique_dicts, out_root / "all_samples.jsonl")

    splits = group_aware_split(
        unique_dicts, group_key="session_id", train_ratio=0.70, val_ratio=0.15, seed=42
    )
    for split_name, rows in splits.items():
        save_jsonl_samples(rows, out_root / f"{split_name}.jsonl")

    summary = {
        "device_model": model_name,
        "android_api": android_api,
        "software_version": build_id,
        "profile": profile,
        "total_collected": len(collected),
        "duplicates_removed": dupes_removed,
        "unique_samples": len(unique_dicts),
        "splits": {k: len(v) for k, v in splits.items()},
        "output_dir": str(out_root),
        "captures": capture_log,
    }
    (out_root / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Automated ADB dataset collector for Android phones & emulators."
    )
    parser.add_argument("--profile", default="android-phone", help="Domain Pack profile")
    parser.add_argument("--output-dir", default="data/processed/pixel8_dataset")
    parser.add_argument("--repeats", type=int, default=1, help="Number of passes over scenarios")
    parser.add_argument(
        "--input-modes",
        nargs="+",
        default=["mixed", "raw"],
        choices=["mixed", "raw", "normalized"],
    )
    parser.add_argument("--max-lines", type=int, default=40, help="Max log lines retained per sample")
    parser.add_argument("--serial", help="ADB device serial (e.g., emulator-5554)")
    parser.add_argument("--adb-path", help="Explicit path to adb binary")
    parser.add_argument("--save-captures", action="store_true", help="Also save pruned sanitized logs")
    args = parser.parse_args(argv)

    summary = collect_adb_dataset(
        profile=args.profile,
        output_dir=args.output_dir,
        repeats=args.repeats,
        input_modes=args.input_modes,
        max_lines_per_sample=args.max_lines,
        serial=args.serial,
        adb_path=args.adb_path,
        save_raw_sanitized=args.save_captures,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
