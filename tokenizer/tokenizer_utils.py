"""Tokenizer constants and wrapper for AutoLog-R1 32K Byte-Level BPE."""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Union

from tokenizers import Tokenizer


PAD_TOKEN = "<|pad|>"
UNK_TOKEN = "<|unk|>"
BOS_TOKEN = "<|bos|>"
EOS_TOKEN = "<|eos|>"
SYSTEM_TOKEN = "<|system|>"
USER_TOKEN = "<|user|>"
ASSISTANT_TOKEN = "<|assistant|>"
LOG_TOKEN = "<|log|>"
EVENT_TOKEN = "<|event|>"
TIMESTAMP_TOKEN = "<|timestamp|>"
COMPONENT_TOKEN = "<|component|>"
EVIDENCE_TOKEN = "<|evidence|>"
DIAGNOSIS_TOKEN = "<|diagnosis|>"
JSON_START_TOKEN = "<|json_start|>"
JSON_END_TOKEN = "<|json_end|>"

SPECIAL_TOKENS: tuple[str, ...] = (
    PAD_TOKEN,
    UNK_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    SYSTEM_TOKEN,
    USER_TOKEN,
    ASSISTANT_TOKEN,
    LOG_TOKEN,
    EVENT_TOKEN,
    TIMESTAMP_TOKEN,
    COMPONENT_TOKEN,
    EVIDENCE_TOKEN,
    DIAGNOSIS_TOKEN,
    JSON_START_TOKEN,
    JSON_END_TOKEN,
)

DEFAULT_EVAL_IDENTIFIERS: tuple[str, ...] = (
    "ActivityManager",
    "ActivityTaskManager",
    "AndroidRuntime",
    "FATAL EXCEPTION",
    "BluetoothAdapter",
    "BluetoothDevice",
    "BOND_BONDED",
    "BOND_NONE",
    "WifiClientModeImpl",
    "ConnectivityService",
    "DCSM_DEVICE_CONNECTED",
    "USB_DEVICE_ATTACHED",
    "ProjectionManager",
    "AUDIOFOCUS_GAIN",
)


class AutoLogTokenizer:
    """Thin ergonomic wrapper around Hugging Face Byte-Level BPE Tokenizer."""

    def __init__(self, backend: Tokenizer) -> None:
        self._tok = backend

    @classmethod
    def load(cls, path: Union[str, Path]) -> "AutoLogTokenizer":
        return cls(Tokenizer.from_file(str(path)))

    def save(self, path: Union[str, Path]) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        self._tok.save(str(out))
        return out

    @property
    def vocab_size(self) -> int:
        return int(self._tok.get_vocab_size())

    def token_to_id(self, token: str) -> int:
        tid = self._tok.token_to_id(token)
        if tid is None:
            raise KeyError(f"Special token '{token}' not present in tokenizer vocabulary")
        return int(tid)

    @property
    def pad_id(self) -> int:
        return self.token_to_id(PAD_TOKEN)

    @property
    def unk_id(self) -> int:
        return self.token_to_id(UNK_TOKEN)

    @property
    def bos_id(self) -> int:
        return self.token_to_id(BOS_TOKEN)

    @property
    def eos_id(self) -> int:
        return self.token_to_id(EOS_TOKEN)

    @property
    def diagnosis_id(self) -> int:
        return self.token_to_id(DIAGNOSIS_TOKEN)

    @property
    def json_start_id(self) -> int:
        return self.token_to_id(JSON_START_TOKEN)

    @property
    def json_end_id(self) -> int:
        return self.token_to_id(JSON_END_TOKEN)

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> List[int]:
        ids = list(self._tok.encode(text).ids)
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = False) -> str:
        return self._tok.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def encode_batch(self, texts: Sequence[str]) -> List[List[int]]:
        return [list(enc.ids) for enc in self._tok.encode_batch(list(texts))]
