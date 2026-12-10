"""Export AutoLog-R1 PyTorch checkpoints to Hugging Face LlamaForCausalLM format for GGUF/Ollama/LM Studio."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from typing import Any, Dict, Optional, Sequence, Union

import torch

from autolog.data.dataset_builder import DEFAULT_SYSTEM_PROMPT
from autolog.model.config import AutoLogConfig
from autolog.model.model import AutoLogR1
from autolog.training.checkpoint import load_checkpoint
from tokenizer.tokenizer_utils import (
    BOS_TOKEN,
    EOS_TOKEN,
    JSON_END_TOKEN,
    PAD_TOKEN,
    SPECIAL_TOKENS,
    UNK_TOKEN,
    AutoLogTokenizer,
)


_DTYPE_MAP = {
    "fp16": (torch.float16, "float16"),
    "bf16": (torch.bfloat16, "bfloat16"),
    "fp32": (torch.float32, "float32"),
}


def convert_state_dict_to_hf(
    state_dict: Dict[str, torch.Tensor],
    *,
    n_layers: int,
    tie_embeddings: bool = True,
    dtype: torch.dtype = torch.float16,
    untie_on_export: bool = False,
) -> Dict[str, torch.Tensor]:
    """Map AutoLogR1 weights directly to Hugging Face LlamaForCausalLM parameter names.

    Because AutoLogR1 uses half-split RoPE, Pre-RMSNorm, bias-free Q/K/V/O, and SwiGLU,
    no Q/K weight permutation is required for llama.cpp GGUF conversion.
    """
    hf_sd: Dict[str, torch.Tensor] = {}

    def _cast(t: torch.Tensor) -> torch.Tensor:
        return t.detach().to(device="cpu", dtype=dtype).contiguous()

    hf_sd["model.embed_tokens.weight"] = _cast(state_dict["tok_embeddings.weight"])

    for i in range(n_layers):
        src = f"layers.{i}"
        dst = f"model.layers.{i}"
        hf_sd[f"{dst}.input_layernorm.weight"] = _cast(state_dict[f"{src}.attn_norm.weight"])
        hf_sd[f"{dst}.self_attn.q_proj.weight"] = _cast(state_dict[f"{src}.attn.q_proj.weight"])
        hf_sd[f"{dst}.self_attn.k_proj.weight"] = _cast(state_dict[f"{src}.attn.k_proj.weight"])
        hf_sd[f"{dst}.self_attn.v_proj.weight"] = _cast(state_dict[f"{src}.attn.v_proj.weight"])
        hf_sd[f"{dst}.self_attn.o_proj.weight"] = _cast(state_dict[f"{src}.attn.o_proj.weight"])
        hf_sd[f"{dst}.post_attention_layernorm.weight"] = _cast(state_dict[f"{src}.mlp_norm.weight"])
        hf_sd[f"{dst}.mlp.gate_proj.weight"] = _cast(state_dict[f"{src}.mlp.gate_proj.weight"])
        hf_sd[f"{dst}.mlp.up_proj.weight"] = _cast(state_dict[f"{src}.mlp.up_proj.weight"])
        hf_sd[f"{dst}.mlp.down_proj.weight"] = _cast(state_dict[f"{src}.mlp.down_proj.weight"])

    hf_sd["model.norm.weight"] = _cast(state_dict["norm.weight"])

    if not tie_embeddings or untie_on_export:
        # Clone to guarantee distinct storage for safetensors serialization
        hf_sd["lm_head.weight"] = _cast(state_dict["lm_head.weight"]).clone()

    return hf_sd


def build_hf_config(
    config: AutoLogConfig,
    *,
    tokenizer: Optional[AutoLogTokenizer] = None,
    torch_dtype_name: str = "float16",
    untie_on_export: bool = False,
) -> Dict[str, Any]:
    """Generate a LlamaForCausalLM-compatible Hugging Face config.json dictionary."""
    bos_id = tokenizer.bos_id if tokenizer else 2
    eos_id = tokenizer.eos_id if tokenizer else 3
    pad_id = tokenizer.pad_id if tokenizer else 0

    return {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": config.vocab_size,
        "hidden_size": config.hidden_size,
        "intermediate_size": config.intermediate_size,
        "num_hidden_layers": config.n_layers,
        "num_attention_heads": config.n_heads,
        "num_key_value_heads": config.n_heads,
        "max_position_embeddings": config.max_seq_len,
        "rms_norm_eps": config.rms_norm_eps,
        "rope_theta": config.rope_theta,
        "hidden_act": "silu",
        "attention_bias": False,
        "mlp_bias": False,
        "tie_word_embeddings": bool(config.tie_embeddings and not untie_on_export),
        "bos_token_id": bos_id,
        "eos_token_id": eos_id,
        "pad_token_id": pad_id,
        "torch_dtype": torch_dtype_name,
    }


def _build_tokenizer_configs(tokenizer: AutoLogTokenizer, max_seq_len: int) -> tuple[Dict[str, Any], Dict[str, Any]]:
    added_decoder: Dict[str, Any] = {}
    for tok in SPECIAL_TOKENS:
        tid = tokenizer.token_to_id(tok)
        added_decoder[str(tid)] = {
            "content": tok,
            "lstrip": False,
            "normalized": False,
            "rstrip": False,
            "single_word": False,
            "special": True,
        }

    tok_config = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "model_max_length": max_seq_len,
        "bos_token": BOS_TOKEN,
        "eos_token": EOS_TOKEN,
        "unk_token": UNK_TOKEN,
        "pad_token": PAD_TOKEN,
        "add_bos_token": False,
        "add_eos_token": False,
        "clean_up_tokenization_spaces": False,
        "added_tokens_decoder": added_decoder,
    }
    special_map = {
        "bos_token": BOS_TOKEN,
        "eos_token": EOS_TOKEN,
        "unk_token": UNK_TOKEN,
        "pad_token": PAD_TOKEN,
        "additional_special_tokens": [
            t for t in SPECIAL_TOKENS if t not in (BOS_TOKEN, EOS_TOKEN, UNK_TOKEN, PAD_TOKEN)
        ],
    }
    return tok_config, special_map


def _build_ollama_modelfile(gguf_filename: str, max_seq_len: int) -> str:
    return (
        f"FROM ./{gguf_filename}\n\n"
        f"PARAMETER temperature 0\n"
        f"PARAMETER num_ctx {max_seq_len}\n"
        f'PARAMETER stop "{JSON_END_TOKEN}"\n'
        f'PARAMETER stop "{EOS_TOKEN}"\n\n'
        f'SYSTEM """{DEFAULT_SYSTEM_PROMPT}"""\n'
    )


def export_to_hf(
    *,
    checkpoint_path: Union[str, Path],
    output_dir: Union[str, Path],
    model_config_path: Optional[Union[str, Path]] = None,
    tokenizer_path: Optional[Union[str, Path]] = None,
    dtype: str = "fp16",
    untie_on_export: bool = False,
) -> Dict[str, Any]:
    """Export an AutoLog-R1 checkpoint to a Hugging Face LlamaForCausalLM folder + Ollama Modelfile."""
    if dtype not in _DTYPE_MAP:
        raise ValueError(f"Unsupported dtype '{dtype}'. Choose from {list(_DTYPE_MAP)}")
    torch_dtype, hf_dtype_name = _DTYPE_MAP[dtype]

    ckpt_raw = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    if model_config_path is not None:
        cfg = AutoLogConfig.from_yaml(model_config_path)
    elif "model_config" in ckpt_raw:
        cfg = AutoLogConfig.from_dict(ckpt_raw["model_config"])
    else:
        raise ValueError("model_config_path is required when checkpoint lacks 'model_config'")

    model = AutoLogR1(cfg)
    load_checkpoint(checkpoint_path, model=model, map_location="cpu")

    tokenizer = AutoLogTokenizer.load(tokenizer_path) if tokenizer_path else None
    hf_sd = convert_state_dict_to_hf(
        model.state_dict(),
        n_layers=cfg.n_layers,
        tie_embeddings=cfg.tie_embeddings,
        dtype=torch_dtype,
        untie_on_export=untie_on_export,
    )

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # Save weights (prefer safetensors when installed, else pytorch_model.bin)
    weights_file: Path
    try:
        from safetensors.torch import save_file

        weights_file = out_root / "model.safetensors"
        save_file(hf_sd, str(weights_file))
    except ImportError:
        weights_file = out_root / "pytorch_model.bin"
        torch.save(hf_sd, weights_file)

    hf_config = build_hf_config(
        cfg,
        tokenizer=tokenizer,
        torch_dtype_name=hf_dtype_name,
        untie_on_export=untie_on_export,
    )
    (out_root / "config.json").write_text(json.dumps(hf_config, indent=2), encoding="utf-8")

    if tokenizer is not None and tokenizer_path is not None:
        shutil.copy2(Path(tokenizer_path), out_root / "tokenizer.json")
        tok_cfg, special_map = _build_tokenizer_configs(tokenizer, cfg.max_seq_len)
        (out_root / "tokenizer_config.json").write_text(json.dumps(tok_cfg, indent=2), encoding="utf-8")
        (out_root / "special_tokens_map.json").write_text(json.dumps(special_map, indent=2), encoding="utf-8")

    gguf_name = f"{cfg.name}-{dtype}.gguf"
    modelfile_path = out_root / "Modelfile.ollama"
    modelfile_path.write_text(_build_ollama_modelfile(gguf_name, cfg.max_seq_len), encoding="utf-8")

    return {
        "output_dir": str(out_root),
        "weights_file": str(weights_file),
        "tensor_count": len(hf_sd),
        "model_name": cfg.name,
        "dtype": hf_dtype_name,
        "modelfile": str(modelfile_path),
        "next_gguf_command": f"python convert_hf_to_gguf.py {out_root} --outfile {out_root / gguf_name} --outtype {dtype}",
        "next_ollama_command": f"ollama create {cfg.name} -f {modelfile_path}",
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export AutoLog-R1 checkpoint to HF LlamaForCausalLM format for GGUF / Ollama / LM Studio."
    )
    parser.add_argument("--checkpoint", required=True, help="Path to AutoLog-R1 .pt checkpoint")
    parser.add_argument("--output-dir", required=True, help="Destination Hugging Face export directory")
    parser.add_argument("--model-config", help="Optional model YAML (auto-read from checkpoint if omitted)")
    parser.add_argument("--tokenizer", help="Path to tokenizer.json")
    parser.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
    parser.add_argument("--untie-on-export", action="store_true", help="Write explicit lm_head.weight even when tied")
    args = parser.parse_args(argv)

    summary = export_to_hf(
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        model_config_path=args.model_config,
        tokenizer_path=args.tokenizer,
        dtype=args.dtype,
        untie_on_export=args.untie_on_export,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
