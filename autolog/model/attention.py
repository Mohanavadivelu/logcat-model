"""Causal multi-head self-attention with RoPE and PyTorch SDPA."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from autolog.model.config import AutoLogConfig
from autolog.model.embeddings import apply_rotary_emb


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention using RoPE and scaled_dot_product_attention."""

    def __init__(self, config: AutoLogConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.hidden_size = config.hidden_size
        self.dropout = config.dropout

        self.q_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.o_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.resid_dropout = nn.Dropout(self.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rotary_emb(q, k, cos, sin)

        attn_dropout = self.dropout if self.training else 0.0
        if attention_mask is None:
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=attn_dropout, is_causal=True
            )
        else:
            causal = torch.tril(
                torch.ones((seq_len, seq_len), dtype=torch.bool, device=x.device)
            )[None, None, :, :]
            key_valid = attention_mask.bool()[:, None, None, :]
            diag = torch.eye(seq_len, dtype=torch.bool, device=x.device)[None, None, :, :]
            combined_mask = (causal & key_valid) | diag
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=combined_mask, dropout_p=attn_dropout, is_causal=False
            )

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_size)
        return self.resid_dropout(self.o_proj(attn_out))
