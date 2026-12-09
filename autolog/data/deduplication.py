"""Exact deduplication and leak-free group-aware dataset splitting."""

from __future__ import annotations

import hashlib
import random
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple


def canonical_log_hash(input_logs: Sequence[Mapping[str, Any]]) -> str:
    """Compute a deterministic SHA-256 fingerprint over (tag, level, message) lines."""
    hasher = hashlib.sha256()
    for row in input_logs:
        tag = str(row.get("tag", "")).strip()
        level = str(row.get("level", "")).strip()
        msg = str(row.get("message", "")).strip()
        hasher.update(f"{level}|{tag}|{msg}\n".encode("utf-8"))
    return hasher.hexdigest()


def deduplicate_samples(
    samples: Sequence[Mapping[str, Any]],
) -> Tuple[List[Dict[str, Any]], int]:
    """Remove exact-duplicate diagnostic samples based on canonical log fingerprint + input_mode."""
    seen: set[Tuple[str, str, str]] = set()
    unique: List[Dict[str, Any]] = []
    removed = 0

    for sample in samples:
        key = (
            str(sample.get("platform_profile", "")),
            str(sample.get("input_mode", "mixed")),
            canonical_log_hash(sample.get("input_logs", [])),
        )
        if key in seen:
            removed += 1
            continue
        seen.add(key)
        unique.append(dict(sample))

    return unique, removed


def _extract_group_key(sample: Mapping[str, Any], primary_key: str) -> str:
    prov = sample.get("provenance") or {}
    if isinstance(prov, Mapping) and prov.get(primary_key):
        return str(prov[primary_key])
    if sample.get(primary_key):
        return str(sample[primary_key])
    return str(sample.get("sample_id", id(sample)))


def group_aware_split(
    samples: Sequence[Mapping[str, Any]],
    *,
    group_key: str = "session_id",
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    seed: int = 42,
) -> Dict[str, List[Dict[str, Any]]]:
    """Split samples into train/val/test without leaking any group across splits."""
    if not (0.0 < train_ratio < 1.0) or not (0.0 <= val_ratio < 1.0) or (train_ratio + val_ratio) > 1.0:
        raise ValueError("Invalid split ratios: require train_ratio > 0, val_ratio >= 0, sum <= 1.0")

    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for s in samples:
        gk = _extract_group_key(s, group_key)
        grouped.setdefault(gk, []).append(dict(s))

    group_ids = sorted(grouped.keys())
    rng = random.Random(seed)
    rng.shuffle(group_ids)

    total = len(samples)
    train_target = int(round(total * train_ratio))
    val_target = int(round(total * val_ratio))

    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for idx, gid in enumerate(group_ids):
        bucket = grouped[gid]
        remaining_groups = len(group_ids) - idx
        # Ensure val and test receive at least one group when >= 3 groups exist and ratios > 0
        if len(splits["train"]) < train_target and not (
            val_ratio > 0 and len(splits["val"]) == 0 and remaining_groups <= 2
        ) and not (
            (1.0 - train_ratio - val_ratio) > 0 and len(splits["test"]) == 0 and remaining_groups <= 1
        ):
            splits["train"].extend(bucket)
        elif val_ratio > 0 and (
            len(splits["val"]) < val_target
            or (len(splits["val"]) == 0 and remaining_groups > 1)
        ):
            splits["val"].extend(bucket)
        else:
            splits["test"].extend(bucket)

    return splits
