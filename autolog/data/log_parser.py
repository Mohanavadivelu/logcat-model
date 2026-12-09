"""Universal Android log parser (Logcat threadtime/brief/time, dmesg, and structured lines)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
import re
from typing import Iterable, List, Optional, Sequence


_BUFFER_HEADER_RE = re.compile(r"^-{5,}\s+beginning of\s+(\w+)\s*$")

# 03-14 10:15:02.104  1245  1302 I BluetoothAdapter: startDiscovery
# Also supports optional YYYY- prefix: 2026-03-14 10:15:02.104 ...
_THREADTIME_RE = re.compile(
    r"^(?:(?P<year>\d{4})-)?(?P<month>\d{2})-(?P<day>\d{2})\s+"
    r"(?P<hour>\d{2}):(?P<minute>\d{2}):(?P<second>\d{2})\.(?P<ms>\d{3})\s+"
    r"(?P<pid>\d+)\s+(?P<tid>\d+)\s+(?P<level>[VDIWEF])\s+"
    r"(?P<tag>[^:]+?)\s*:\s?(?P<message>.*)$"
)

# 03-14 10:15:02.104 I/ActivityManager( 1245): Start proc ...
_TIME_FMT_RE = re.compile(
    r"^(?:(?P<year>\d{4})-)?(?P<month>\d{2})-(?P<day>\d{2})\s+"
    r"(?P<hour>\d{2}):(?P<minute>\d{2}):(?P<second>\d{2})\.(?P<ms>\d{3})\s+"
    r"(?P<level>[VDIWEF])/(?P<tag>[^(\s]+)\s*\(\s*(?P<pid>\d+)\s*\)\s*:\s?(?P<message>.*)$"
)

# I/ActivityManager( 1245): Start proc ...
_BRIEF_RE = re.compile(
    r"^(?P<level>[VDIWEF])/(?P<tag>[^(\s]+)\s*\(\s*(?P<pid>\d+)\s*\)\s*:\s?(?P<message>.*)$"
)

# [  124.502110] usb 1-1: new high-speed USB device
_DMESG_RE = re.compile(
    r"^\[\s*(?P<sec>\d+)\.(?P<usec>\d{1,6})\]\s+(?P<tag>[^:]{1,48}):\s?(?P<message>.*)$"
)

# [+1000ms] I DCSM: Bluetooth discovery started  OR  [1000] DCSM: Bluetooth discovery started
_RELATIVE_RE = re.compile(
    r"^\[\+?(?P<ms>\d+)(?:ms)?\]\s+(?:(?P<level>[VDIWEF])\s+)?(?P<tag>[^:]+?)\s*:\s?(?P<message>.*)$"
)


@dataclass(frozen=True)
class LogRecord:
    """Canonical parsed Android log line."""

    line_id: int
    raw_timestamp: Optional[str]
    timestamp_ms: int
    delta_ms: int
    buffer: str
    pid: Optional[int]
    tid: Optional[int]
    level: str
    tag: str
    message: str
    repeat_count: int = 1
    authority: str = "parsed_log"
    clock_adjusted: bool = False

    def to_dict(self) -> dict:
        return {
            "line_id": self.line_id,
            "raw_timestamp": self.raw_timestamp,
            "timestamp_ms": self.timestamp_ms,
            "delta_ms": self.delta_ms,
            "buffer": self.buffer,
            "pid": self.pid,
            "tid": self.tid,
            "level": self.level,
            "tag": self.tag,
            "message": self.message,
            "repeat_count": self.repeat_count,
            "authority": self.authority,
            "clock_adjusted": self.clock_adjusted,
        }


def _match_wall_clock_ms(m: re.Match[str], default_year: int) -> tuple[str, int]:
    year = int(m.group("year")) if m.group("year") else default_year
    dt = datetime(
        year=year,
        month=int(m.group("month")),
        day=int(m.group("day")),
        hour=int(m.group("hour")),
        minute=int(m.group("minute")),
        second=int(m.group("second")),
        microsecond=int(m.group("ms")) * 1000,
    )
    raw_ts = dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{int(m.group('ms')):03d}Z"
    abs_ms = int(dt.timestamp() * 1000)
    return raw_ts, abs_ms


def parse_log_lines(
    lines: Iterable[str],
    *,
    start_line_id: int = 1,
    default_buffer: str = "main",
    default_year: int = 2026,
) -> List[LogRecord]:
    """Parse raw Android Logcat / dmesg lines into normalized, monotonic LogRecords."""
    parsed_raw: list[tuple[Optional[str], Optional[int], str, Optional[int], Optional[int], str, str, str]] = []
    current_buffer = default_buffer

    for raw_line in lines:
        line = raw_line.rstrip("\r\n")
        if not line.strip():
            continue

        buf_match = _BUFFER_HEADER_RE.match(line)
        if buf_match:
            current_buffer = buf_match.group(1).lower()
            continue

        m = _THREADTIME_RE.match(line)
        if m:
            raw_ts, abs_ms = _match_wall_clock_ms(m, default_year)
            parsed_raw.append(
                (
                    raw_ts,
                    abs_ms,
                    current_buffer,
                    int(m.group("pid")),
                    int(m.group("tid")),
                    m.group("level"),
                    m.group("tag").strip(),
                    m.group("message"),
                )
            )
            continue

        m = _TIME_FMT_RE.match(line)
        if m:
            raw_ts, abs_ms = _match_wall_clock_ms(m, default_year)
            parsed_raw.append(
                (
                    raw_ts,
                    abs_ms,
                    current_buffer,
                    int(m.group("pid")),
                    None,
                    m.group("level"),
                    m.group("tag").strip(),
                    m.group("message"),
                )
            )
            continue

        m = _BRIEF_RE.match(line)
        if m:
            parsed_raw.append(
                (
                    None,
                    None,
                    current_buffer,
                    int(m.group("pid")),
                    None,
                    m.group("level"),
                    m.group("tag").strip(),
                    m.group("message"),
                )
            )
            continue

        m = _DMESG_RE.match(line)
        if m:
            sec = int(m.group("sec"))
            usec_str = m.group("usec").ljust(6, "0")
            abs_ms = sec * 1000 + int(usec_str) // 1000
            raw_ts = f"{sec}.{m.group('usec')}"
            parsed_raw.append(
                (
                    raw_ts,
                    abs_ms,
                    "kernel",
                    None,
                    None,
                    "I",
                    m.group("tag").strip(),
                    m.group("message"),
                )
            )
            continue

        m = _RELATIVE_RE.match(line)
        if m:
            abs_ms = int(m.group("ms"))
            parsed_raw.append(
                (
                    f"+{abs_ms}ms",
                    abs_ms,
                    current_buffer,
                    None,
                    None,
                    m.group("level") or "I",
                    m.group("tag").strip(),
                    m.group("message"),
                )
            )
            continue

        # Fallback: preserve unparsed continuation/stack-trace lines so evidence is never lost
        parsed_raw.append((None, None, current_buffer, None, None, "I", "UNPARSED", line))

    records: List[LogRecord] = []
    base_abs_ms: Optional[int] = None
    prev_rel_ms = 0
    prev_abs_ms: Optional[int] = None
    next_id = start_line_id

    for raw_ts, abs_ms, buf, pid, tid, level, tag, msg in parsed_raw:
        clock_adjusted = False
        if abs_ms is not None:
            if base_abs_ms is None:
                base_abs_ms = abs_ms
                rel_ms = 0
                delta_ms = 0
            else:
                raw_delta = abs_ms - (prev_abs_ms if prev_abs_ms is not None else base_abs_ms)
                if raw_delta < 0:
                    # Handle NTP/NITZ clock jumps without breaking monotonic window timestamps
                    clock_adjusted = True
                    delta_ms = 0
                    rel_ms = prev_rel_ms
                    base_abs_ms = abs_ms - prev_rel_ms
                else:
                    delta_ms = raw_delta
                    rel_ms = prev_rel_ms + delta_ms
            prev_abs_ms = abs_ms
        else:
            delta_ms = 0
            rel_ms = prev_rel_ms

        records.append(
            LogRecord(
                line_id=next_id,
                raw_timestamp=raw_ts,
                timestamp_ms=rel_ms,
                delta_ms=delta_ms,
                buffer=buf,
                pid=pid,
                tid=tid,
                level=level,
                tag=tag,
                message=msg,
                clock_adjusted=clock_adjusted,
            )
        )
        prev_rel_ms = rel_ms
        next_id += 1

    return records


def fold_bursts(records: Sequence[LogRecord], *, max_gap_ms: int = 1000) -> List[LogRecord]:
    """Collapse consecutive identical (tag, level, message) lines within max_gap_ms."""
    if not records:
        return []

    folded: List[LogRecord] = [records[0]]
    for rec in records[1:]:
        prev = folded[-1]
        same_signature = (
            prev.tag == rec.tag
            and prev.level == rec.level
            and prev.message == rec.message
            and prev.buffer == rec.buffer
        )
        if same_signature and (rec.timestamp_ms - prev.timestamp_ms) <= max_gap_ms:
            folded[-1] = replace(prev, repeat_count=prev.repeat_count + rec.repeat_count)
        else:
            folded.append(rec)
    return folded


def segment_windows(records: Sequence[LogRecord], *, window_ms: int = 20000) -> List[List[LogRecord]]:
    """Split chronological records into bounded time windows preserving original line_ids."""
    if not records:
        return []
    if window_ms <= 0:
        raise ValueError("window_ms must be positive")

    windows: List[List[LogRecord]] = []
    current: List[LogRecord] = [records[0]]
    window_start = records[0].timestamp_ms

    for rec in records[1:]:
        if (rec.timestamp_ms - window_start) > window_ms:
            windows.append(current)
            current = [rec]
            window_start = rec.timestamp_ms
        else:
            current.append(rec)

    if current:
        windows.append(current)
    return windows
