"""Sequence packing and shard I/O for causal language-model pretraining."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np


def pack_token_sequences(
    token_sequences: Iterable[Sequence[int]],
    *,
    seq_len: int,
    eos_id: int,
    drop_remainder: bool = True,
    pad_id: int = 0,
    dtype: np.dtype = np.uint32,
) -> np.ndarray:
    """Pack variable-length token documents into fixed [N, seq_len + 1] blocks separated by eos_id.

    Each block has length ``seq_len + 1`` so causal next-token alignment is exact:
      input_ids = block[:-1]   (length seq_len)
      targets   = block[1:]    (length seq_len)
    """
    if seq_len <= 0:
        raise ValueError("seq_len must be positive")

    block_size = seq_len + 1
    stream: List[int] = []
    for seq in token_sequences:
        if not seq:
            continue
        stream.extend(int(t) for t in seq)
        if stream[-1] != eos_id:
            stream.append(int(eos_id))

    if not stream:
        return np.empty((0, block_size), dtype=dtype)

    n_full = len(stream) // block_size
    remainder = len(stream) % block_size

    if n_full == 0 and drop_remainder:
        return np.empty((0, block_size), dtype=dtype)

    if remainder > 0 and not drop_remainder:
        stream.extend([int(pad_id)] * (block_size - remainder))
        n_blocks = n_full + 1
    else:
        stream = stream[: n_full * block_size]
        n_blocks = n_full

    return np.asarray(stream, dtype=dtype).reshape(n_blocks, block_size)


def save_packed_shard(blocks: np.ndarray, path: Union[str, Path]) -> Path:
    """Persist packed [N, seq_len + 1] token blocks to a NumPy shard."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, blocks)
    return out


def load_packed_shard(path: Union[str, Path], *, mmap: bool = False) -> np.ndarray:
    """Load packed [N, seq_len + 1] token blocks from disk."""
    mode = "r" if mmap else None
    return np.load(Path(path), mmap_mode=mode)


class PackedCausalDataset:
    """Indexable dataset yielding aligned (input_ids, targets) for causal LM training."""

    def __init__(self, blocks: np.ndarray, *, as_torch: bool = False) -> None:
        if blocks.ndim != 2 or blocks.shape[1] < 2:
            raise ValueError("blocks must have shape [N, seq_len + 1] with seq_len >= 1")
        self.blocks = blocks
        self.as_torch = as_torch

    @classmethod
    def from_shard(cls, path: Union[str, Path], *, mmap: bool = False, as_torch: bool = False) -> "PackedCausalDataset":
        return cls(load_packed_shard(path, mmap=mmap), as_torch=as_torch)

    def __len__(self) -> int:
        return int(self.blocks.shape[0])

    def __getitem__(self, idx: int) -> Tuple[object, object]:
        row = self.blocks[idx]
        inp = row[:-1].astype(np.int64, copy=False)
        tgt = row[1:].astype(np.int64, copy=False)
        if self.as_torch:
            import torch

            return torch.from_numpy(inp.copy()), torch.from_numpy(tgt.copy())
        return inp, tgt
