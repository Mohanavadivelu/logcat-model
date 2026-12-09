"""Inspection and token-efficiency evaluation for AutoLog-R1 tokenizers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from tokenizer.tokenizer_utils import (
    DEFAULT_EVAL_IDENTIFIERS,
    SPECIAL_TOKENS,
    AutoLogTokenizer,
)


def evaluate_tokenizer(
    tokenizer: AutoLogTokenizer,
    *,
    log_lines: Sequence[str] = (),
    diagnostic_prompts: Sequence[str] = (),
    identifiers: Sequence[str] = DEFAULT_EVAL_IDENTIFIERS,
) -> Dict[str, Any]:
    """Compute held-out compression, identifier fragmentation, and special-token integrity."""
    special_ok = True
    broken_specials = []
    for tok in SPECIAL_TOKENS:
        ids = tokenizer.encode(tok)
        if len(ids) != 1 or ids[0] != tokenizer.token_to_id(tok):
            special_ok = False
            broken_specials.append(tok)

    line_lengths = [len(tokenizer.encode(line)) for line in log_lines]
    prompt_lengths = [len(tokenizer.encode(p)) for p in diagnostic_prompts]

    frag_map = {ident: len(tokenizer.encode(ident)) for ident in identifiers}
    avg_frag = (sum(frag_map.values()) / len(frag_map)) if frag_map else 0.0

    # Round-trip exactness check across all supplied text samples
    all_samples = list(log_lines) + list(diagnostic_prompts)
    exact_matches = 0
    for sample in all_samples:
        reconstructed = tokenizer.decode(tokenizer.encode(sample), skip_special_tokens=False)
        if reconstructed == sample:
            exact_matches += 1
    round_trip_rate = (exact_matches / len(all_samples)) if all_samples else 1.0

    return {
        "vocab_size": tokenizer.vocab_size,
        "special_token_integrity": special_ok,
        "broken_special_tokens": broken_specials,
        "avg_tokens_per_log_line": (
            round(sum(line_lengths) / len(line_lengths), 2) if line_lengths else 0.0
        ),
        "avg_tokens_per_prompt": (
            round(sum(prompt_lengths) / len(prompt_lengths), 2) if prompt_lengths else 0.0
        ),
        "avg_identifier_tokens": round(avg_frag, 2),
        "identifier_fragmentation": frag_map,
        "round_trip_exact_rate": round(round_trip_rate, 4),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect a trained AutoLog-R1 tokenizer.")
    parser.add_argument("--tokenizer", required=True, help="Path to tokenizer.json")
    parser.add_argument("--sample-logs", help="Optional text file of held-out log lines")
    args = parser.parse_args(argv)

    tok = AutoLogTokenizer.load(args.tokenizer)
    lines = (
        Path(args.sample_logs).read_text(encoding="utf-8").splitlines()
        if args.sample_logs
        else []
    )
    report = evaluate_tokenizer(tok, log_lines=lines)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
