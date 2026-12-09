"""Supervised Fine-Tuning (SFT) dataset and dynamic padding collator."""

from __future__ import annotations

from typing import List, Mapping, Sequence, Tuple, Union

import torch
from torch.utils.data import Dataset

from autolog.data.dataset_builder import (
    IGNORE_INDEX,
    DiagnosticSample,
    tokenize_sft_sample,
)
from tokenizer.tokenizer_utils import AutoLogTokenizer


class SFTDiagnosticDataset(Dataset):
    """Dataset yielding tokenized (input_ids, labels) with prompt tokens masked to -100."""

    def __init__(
        self,
        samples: Sequence[Union[DiagnosticSample, Mapping]],
        tokenizer: AutoLogTokenizer,
        *,
        max_seq_len: int = 1024,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.items: List[Tuple[List[int], List[int]]] = [
            tokenize_sft_sample(sample, tokenizer, max_seq_len=max_seq_len)
            for sample in samples
        ]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[List[int], List[int]]:
        return self.items[idx]


def collate_sft_batch(
    batch: Sequence[Tuple[List[int], List[int]]],
    *,
    pad_id: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dynamically pad variable-length SFT samples to the batch maximum length.

    Returns:
      input_ids      : [B, T] long (padded with pad_id)
      labels         : [B, T] long (padded with IGNORE_INDEX = -100)
      attention_mask : [B, T] long (1 for valid tokens, 0 for padding)
    """
    max_len = max(len(inp) for inp, _ in batch)
    bsz = len(batch)

    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    labels = torch.full((bsz, max_len), IGNORE_INDEX, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)

    for row, (inp, lbl) in enumerate(batch):
        length = len(inp)
        input_ids[row, :length] = torch.tensor(inp, dtype=torch.long)
        labels[row, :length] = torch.tensor(lbl, dtype=torch.long)
        attention_mask[row, :length] = 1

    return input_ids, labels, attention_mask
