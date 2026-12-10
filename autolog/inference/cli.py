"""CLI for diagnosing Android log files or live ADB devices/emulators (phones & AAOS)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import List, Optional, Sequence, Tuple

from autolog.data.sanitizer import scan_for_pii
from autolog.inference.diagnostic_pipeline import HybridDiagnosticPipeline
from autolog.inference.llm_backends import OllamaBackend, OpenAICompatibleBackend
from autolog.model.config import AutoLogConfig
from autolog.model.model import AutoLogR1
from autolog.training.checkpoint import load_checkpoint
from tokenizer.tokenizer_utils import AutoLogTokenizer


def discover_adb(explicit_path: Optional[str] = None) -> str:
    """Locate adb executable from explicit flag, PATH, or standard Android SDK directories."""
    if explicit_path:
        p = Path(explicit_path)
        if p.is_file():
            return str(p)
        raise FileNotFoundError(f"Specified adb binary not found: {explicit_path}")

    found = shutil.which("adb")
    if found:
        return found

    candidates: List[Path] = []
    for env_var in ("ANDROID_HOME", "ANDROID_SDK_ROOT"):
        root = os.environ.get(env_var)
        if root:
            candidates.append(Path(root) / "platform-tools" / ("adb.exe" if os.name == "nt" else "adb"))
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        candidates.append(Path(local_app) / "Android" / "Sdk" / "platform-tools" / "adb.exe")
    home = Path.home()
    candidates.append(home / "Android" / "Sdk" / "platform-tools" / "adb")
    candidates.append(home / "Library" / "Android" / "sdk" / "platform-tools" / "adb")

    for cand in candidates:
        if cand.is_file():
            return str(cand)

    raise FileNotFoundError("Could not find 'adb' on PATH or in standard Android SDK locations.")


def _run_adb(adb_bin: str, args: Sequence[str], *, serial: Optional[str] = None) -> str:
    cmd = [adb_bin]
    if serial:
        cmd.extend(["-s", serial])
    cmd.extend(args)
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=True)
    return proc.stdout


def capture_adb_logcat(
    adb_bin: str,
    *,
    serial: Optional[str] = None,
    launch_activity: Optional[str] = None,
    force_stop_package: Optional[str] = None,
    wait_sec: float = 2.0,
    clear_before_launch: bool = True,
) -> Tuple[List[str], int, str]:
    """Capture live threadtime Logcat from an Android device/emulator plus SDK/build metadata."""
    sdk_str = _run_adb(adb_bin, ["shell", "getprop", "ro.build.version.sdk"], serial=serial).strip()
    build_id = _run_adb(adb_bin, ["shell", "getprop", "ro.build.display.id"], serial=serial).strip()
    android_api = int(sdk_str) if sdk_str.isdigit() else 34

    if launch_activity:
        pkg = force_stop_package or launch_activity.split("/")[0]
        _run_adb(adb_bin, ["shell", "am", "force-stop", pkg], serial=serial)
        if clear_before_launch:
            _run_adb(adb_bin, ["logcat", "-c"], serial=serial)
        _run_adb(adb_bin, ["shell", "am", "start", "-W", "-n", launch_activity], serial=serial)
        if wait_sec > 0:
            time.sleep(wait_sec)

    raw_log = _run_adb(adb_bin, ["logcat", "-d", "-v", "threadtime"], serial=serial)
    return raw_log.splitlines(), android_api, build_id or "unknown"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="AutoLog-R1 CLI: Diagnose Android logs from a file or live ADB device/emulator."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--file", help="Path to Android Logcat / dmesg file")
    source.add_argument("--adb", action="store_true", help="Capture live logs from connected Android device/emulator")

    parser.add_argument(
        "--profile",
        default="android-phone",
        help="Domain Pack profile (android-core, android-phone, android-automotive)",
    )
    parser.add_argument("--oem-adapter", help="Optional OEM adapter pack ID")
    parser.add_argument("--android-api", type=int, default=34, help="Android API level (auto-detected with --adb)")
    parser.add_argument("--software-version", default=None, help="Build/software version (auto-detected with --adb)")

    # ADB options
    parser.add_argument("--adb-path", help="Explicit path to adb executable")
    parser.add_argument("--serial", help="Target ADB device serial (e.g., emulator-5554)")
    parser.add_argument(
        "--launch-activity",
        help="Optional Activity to force-stop & cold-start before capturing (e.g., com.android.settings/.Settings)",
    )
    parser.add_argument("--wait-sec", type=float, default=1.5, help="Wait seconds after activity launch")

    # Optional model checkpoint or local Ollama / LM Studio server for hybrid mode
    parser.add_argument("--checkpoint", help="Optional trained AutoLogR1 checkpoint for local PyTorch inference")
    parser.add_argument("--model-config", default="configs/model/autolog_50m.yaml")
    parser.add_argument("--tokenizer", help="Path to tokenizer.json (required with --checkpoint)")
    parser.add_argument("--ollama-model", help="Serve GGUF via local Ollama model name (e.g., autolog-r1-50m)")
    parser.add_argument("--lmstudio-model", help="Serve GGUF via LM Studio / OpenAI-compatible model name")
    parser.add_argument("--api-base", help="Custom base URL for Ollama (default :11434) or LM Studio (default :1234/v1)")
    parser.add_argument("--save-sanitized", help="Optional path to save PII-redacted log lines")
    parser.add_argument("--output", help="Optional path to write JSON diagnostic report")
    args = parser.parse_args(argv)

    if args.file:
        lines = Path(args.file).read_text(encoding="utf-8", errors="replace").splitlines()
        android_api = args.android_api
        sw_version = args.software_version
    else:
        adb_bin = discover_adb(args.adb_path)
        lines, android_api, detected_sw = capture_adb_logcat(
            adb_bin,
            serial=args.serial,
            launch_activity=args.launch_activity,
            wait_sec=args.wait_sec,
        )
        sw_version = args.software_version or detected_sw

    model = None
    tok = None
    backend = None
    if args.ollama_model:
        backend = OllamaBackend(
            args.ollama_model,
            base_url=args.api_base or "http://localhost:11434",
        )
    elif args.lmstudio_model:
        backend = OpenAICompatibleBackend(
            args.lmstudio_model,
            base_url=args.api_base or "http://localhost:1234/v1",
        )
    elif args.checkpoint:
        if not args.tokenizer:
            parser.error("--tokenizer is required when --checkpoint is specified")
        cfg = AutoLogConfig.from_yaml(args.model_config)
        model = AutoLogR1(cfg)
        load_checkpoint(args.checkpoint, model=model, map_location="cpu")
        tok = AutoLogTokenizer.load(args.tokenizer)

    pipeline = HybridDiagnosticPipeline.from_profile(
        args.profile,
        oem_adapter=args.oem_adapter,
        model=model,
        tokenizer=tok,
        backend=backend,
    )
    analysis = pipeline.analyze_lines(lines, android_api=android_api, software_version=sw_version)

    if args.save_sanitized:
        out_san = Path(args.save_sanitized)
        out_san.parent.mkdir(parents=True, exist_ok=True)
        out_san.write_text(
            "\n".join(
                f"L{r.line_id} [+{r.timestamp_ms}ms] {r.level} {r.tag}: {r.message}"
                for r in analysis.sanitized_logs
            ),
            encoding="utf-8",
        )

    pii_leaks = sum(1 for r in analysis.sanitized_logs if scan_for_pii(r.message))
    report_dict = analysis.report.to_dict()
    report_dict["capture_summary"] = {
        "total_lines": len(analysis.sanitized_logs),
        "normalized_events": len(analysis.normalization.events),
        "journeys_detected": len(analysis.journeys),
        "pii_leaks_detected": pii_leaks,
    }
    # Trim verbose unmapped_tags list in CLI output while preserving count
    unmapped = report_dict["validation"].get("unmapped_tags", [])
    if len(unmapped) > 15:
        report_dict["validation"]["unmapped_tags_count"] = len(unmapped)
        report_dict["validation"]["unmapped_tags"] = unmapped[:15]

    rendered = json.dumps(report_dict, indent=2)
    if args.output:
        out_rep = Path(args.output)
        out_rep.parent.mkdir(parents=True, exist_ok=True)
        out_rep.write_text(rendered, encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
