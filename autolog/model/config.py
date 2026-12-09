"""Model configuration dataclass and YAML loader for AutoLog-R1."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Union
import yaml


@dataclass
class AutoLogConfig:
    """Configuration for the AutoLog-R1 decoder-only Transformer."""

    name: str = "autolog-r1-50m"
    vocab_size: int = 32000
    max_seq_len: int = 1024
    n_layers: int = 8
    n_heads: int = 8
    hidden_size: int = 512
    intermediate_size: int = 1408
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    tie_embeddings: bool = True
    dropout: float = 0.0
    gradient_checkpointing: bool = False

    def __post_init__(self) -> None:
        if self.hidden_size % self.n_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even for RoPE")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.n_heads

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AutoLogConfig":
        raw = data.get("model", data)
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        return cls(**filtered)

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "AutoLogConfig":
        content = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(content)
