"""Train a Byte-Level BPE tokenizer for cross-platform Android log diagnostics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Sequence, Union

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from tokenizer.tokenizer_utils import AutoLogTokenizer, SPECIAL_TOKENS, UNK_TOKEN


def iter_corpus_texts(sources: Sequence[Union[str, Path]]) -> Iterator[str]:
    """Yield text documents from plain text files or JSONL files (text/prompt fields)."""
    for src in sources:
        path = Path(src)
        if path.suffix.lower() == ".jsonl":
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        if "text" in obj:
                            yield str(obj["text"])
                        elif "prompt" in obj:
                            yield str(obj["prompt"])
                        else:
                            yield json.dumps(obj, ensure_ascii=False)
                    else:
                        yield str(obj)
        else:
            yield path.read_text(encoding="utf-8")


def train_bpe_tokenizer(
    texts: Iterable[str],
    *,
    vocab_size: int = 32000,
    min_frequency: int = 2,
    output_path: Optional[Union[str, Path]] = None,
) -> AutoLogTokenizer:
    """Train a Byte-Level BPE tokenizer preserving all AutoLog-R1 special tokens."""
    if vocab_size < len(SPECIAL_TOKENS) + 256:
        raise ValueError(
            f"vocab_size ({vocab_size}) must be at least {len(SPECIAL_TOKENS) + 256} for byte-level BPE"
        )

    backend = Tokenizer(models.BPE(unk_token=UNK_TOKEN))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=list(SPECIAL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    backend.train_from_iterator(texts, trainer=trainer)

    wrapped = AutoLogTokenizer(backend)
    if output_path is not None:
        wrapped.save(output_path)
    return wrapped


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Train AutoLog-R1 Byte-Level BPE tokenizer.")
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="Input text or JSONL corpus files.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output path for trained tokenizer JSON (e.g., data/tokenized/tokenizer.json).",
    )
    parser.add_argument("--vocab-size", type=int, default=32000)
    parser.add_argument("--min-frequency", type=int, default=2)
    args = parser.parse_args(argv)

    tok = train_bpe_tokenizer(
        iter_corpus_texts(args.input),
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        output_path=args.output,
    )
    print(f"Saved tokenizer ({tok.vocab_size} tokens) to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
