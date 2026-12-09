"""AutoLog-R1 decoder-only Transformer language model."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from autolog.model.config import AutoLogConfig
from autolog.model.embeddings import RMSNorm, RotaryEmbedding
from autolog.model.initialization import init_autolog_weights
from autolog.model.transformer_block import TransformerBlock


class AutoLogR1(nn.Module):
    """Scratch-trained decoder-only Transformer for Android log understanding."""

    def __init__(self, config: AutoLogConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.emb_dropout = nn.Dropout(config.dropout)
        self.rope = RotaryEmbedding(
            head_dim=config.head_dim,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta,
        )
        self.layers = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        init_autolog_weights(self, n_layers=config.n_layers)

        if config.tie_embeddings:
            self.lm_head.weight = self.tok_embeddings.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        _, seq_len = input_ids.shape
        x = self.emb_dropout(self.tok_embeddings(input_ids))
        cos, sin = self.rope(seq_len, dtype=x.dtype)

        use_ckpt = self.config.gradient_checkpointing and self.training
        for layer in self.layers:
            if use_ckpt:
                x = grad_checkpoint(layer, x, cos, sin, attention_mask, use_reentrant=False)
            else:
                x = layer(x, cos, sin, attention_mask=attention_mask)

        x = self.norm(x)
        return self.lm_head(x)

    def compute_loss(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor,
        *,
        attention_mask: Optional[torch.Tensor] = None,
        ignore_index: int = -100,
    ) -> torch.Tensor:
        logits = self.forward(input_ids, attention_mask=attention_mask)
        return F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            ignore_index=ignore_index,
        )

    def num_parameters(self, *, non_embedding: bool = False) -> int:
        # Count unique parameters (properly handles tied embeddings)
        unique_params = {id(p): p.numel() for p in self.parameters()}
        total = sum(unique_params.values())
        if non_embedding:
            total -= self.tok_embeddings.weight.numel()
        return total
