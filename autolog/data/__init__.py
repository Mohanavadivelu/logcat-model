"""Android log parsing, PII redaction, deduplication, dataset building, and sequence packing."""

from autolog.data.dataset_builder import (
    DEFAULT_SYSTEM_PROMPT,
    IGNORE_INDEX,
    DiagnosticSample,
    build_starter_corpus_samples,
    load_jsonl_samples,
    save_jsonl_samples,
    serialize_diagnostic_prompt,
    tokenize_sft_sample,
)
from autolog.data.deduplication import canonical_log_hash, deduplicate_samples, group_aware_split
from autolog.data.log_parser import LogRecord, fold_bursts, parse_log_lines, segment_windows
from autolog.data.sanitizer import SessionSanitizer, sanitize_records, scan_for_pii
from autolog.data.sequence_packer import (
    PackedCausalDataset,
    load_packed_shard,
    pack_token_sequences,
    save_packed_shard,
)

__all__ = [
    "DEFAULT_SYSTEM_PROMPT",
    "DiagnosticSample",
    "IGNORE_INDEX",
    "LogRecord",
    "PackedCausalDataset",
    "SessionSanitizer",
    "build_starter_corpus_samples",
    "canonical_log_hash",
    "deduplicate_samples",
    "fold_bursts",
    "group_aware_split",
    "load_jsonl_samples",
    "load_packed_shard",
    "pack_token_sequences",
    "parse_log_lines",
    "sanitize_records",
    "save_jsonl_samples",
    "save_packed_shard",
    "scan_for_pii",
    "segment_windows",
    "serialize_diagnostic_prompt",
    "tokenize_sft_sample",
]
