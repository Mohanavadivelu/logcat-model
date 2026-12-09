"""Autoregressive token and text generation for AutoLog-R1."""

from __future__ import annotations

from typing import Optional

import torch

from autolog.model.model import AutoLogR1
from tokenizer.tokenizer_utils import AutoLogTokenizer


@torch.no_grad()
def generate_tokens(
    model: AutoLogR1,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int = 128,
    eos_id: Optional[int] = None,
    temperature: float = 0.0,
    top_k: Optional[int] = None,
) -> torch.Tensor:
    """Autoregressively extend input_ids [B, T] up to max_new_tokens."""
    was_training = model.training
    model.eval()
    tokens = input_ids.clone()

    try:
        for _ in range(max_new_tokens):
            ctx = tokens[:, -model.config.max_seq_len :]
            logits = model(ctx)[:, -1, :]

            if temperature <= 0.0:
                next_tok = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                scaled = logits / temperature
                if top_k is not None and top_k > 0:
                    k = min(top_k, scaled.size(-1))
                    vals, _ = torch.topk(scaled, k)
                    cutoff = vals[:, [-1]]
                    scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))
                probs = torch.softmax(scaled, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)

            tokens = torch.cat([tokens, next_tok], dim=1)
            if eos_id is not None and bool((next_tok == eos_id).all()):
                break
    finally:
        if was_training:
            model.train()

    return tokens


def generate_text(
    model: AutoLogR1,
    tokenizer: AutoLogTokenizer,
    prompt: str,
    *,
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    top_k: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> str:
    """Encode prompt, generate continuation tokens, and decode only the newly generated text."""
    target_device = device or next(model.parameters()).device
    prompt_ids = tokenizer.encode(prompt)
    inp = torch.tensor([prompt_ids], dtype=torch.long, device=target_device)
    out = generate_tokens(
        model,
        inp,
        max_new_tokens=max_new_tokens,
        eos_id=tokenizer.eos_id,
        temperature=temperature,
        top_k=top_k,
    )
    generated_ids = out[0, len(prompt_ids) :].tolist()
    return tokenizer.decode(generated_ids, skip_special_tokens=False)
