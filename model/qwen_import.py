"""Convert a Hugging Face Qwen3 checkpoint into (ArchitectureSpec, state_dict)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import torch

from .architecture_spec import ArchitectureSpec, sequential_spec


def spec_from_hf_config(cfg: dict, name: str = "qwen3_reference") -> ArchitectureSpec:
    return sequential_spec(
        name=name,
        vocab_size=cfg["vocab_size"],
        hidden_dim=cfg["hidden_size"],
        intermediate_dim=cfg["intermediate_size"],
        num_layers=cfg["num_hidden_layers"],
        num_heads=cfg["num_attention_heads"],
        num_kv_heads=cfg["num_key_value_heads"],
        head_dim=cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"],
        rope_theta=float(cfg.get("rope_theta") or (cfg.get("rope_parameters") or {}).get("rope_theta", 1_000_000.0)),
        norm_eps=float(cfg.get("rms_norm_eps", 1e-6)),
        tie_embeddings=bool(cfg.get("tie_word_embeddings", True)),
    )


_LAYER_MAP = {
    "self_attn.q_proj.weight": "attn.q_proj.weight",
    "self_attn.k_proj.weight": "attn.k_proj.weight",
    "self_attn.v_proj.weight": "attn.v_proj.weight",
    "self_attn.o_proj.weight": "attn.o_proj.weight",
    "self_attn.q_norm.weight": "attn.q_norm.weight",
    "self_attn.k_norm.weight": "attn.k_norm.weight",
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "mlp_norm.weight",
    "mlp.gate_proj.weight": "mlp.gate_proj.weight",
    "mlp.up_proj.weight": "mlp.up_proj.weight",
    "mlp.down_proj.weight": "mlp.down_proj.weight",
}


def convert_state_dict(hf_sd: dict[str, torch.Tensor], tie: bool = True) -> dict[str, torch.Tensor]:
    out = {}
    for k, v in hf_sd.items():
        if k == "model.embed_tokens.weight":
            out["embed.weight"] = v
        elif k == "model.norm.weight":
            out["norm.weight"] = v
        elif k == "lm_head.weight":
            if not tie:
                out["lm_head.weight"] = v
        elif k.startswith("model.layers."):
            rest = k[len("model.layers."):]
            idx, sub = rest.split(".", 1)
            if sub in _LAYER_MAP:
                out[f"blocks.block_{idx}.{_LAYER_MAP[sub]}"] = v
            elif "rotary_emb" in sub:
                continue
            else:
                raise KeyError(f"unmapped Qwen3 parameter {k}")
        elif "rotary_emb" in k:
            continue
        else:
            raise KeyError(f"unmapped Qwen3 parameter {k}")
    return out


def load_qwen(path_or_repo: str = "Qwen/Qwen3-0.6B-Base", dtype=torch.float32,
              local_dir: Optional[str] = None):
    """Return (spec, state_dict) for a Qwen3 checkpoint (local dir or hub repo)."""
    from safetensors.torch import load_file

    p = Path(local_dir or path_or_repo)
    if not p.exists():
        from huggingface_hub import snapshot_download
        p = Path(snapshot_download(path_or_repo, allow_patterns=["*.json", "*.safetensors"]))
    cfg = json.loads((p / "config.json").read_text())
    hf_sd = {}
    for f in sorted(p.glob("*.safetensors")):
        hf_sd.update(load_file(str(f)))
    hf_sd = {k: v.to(dtype) for k, v in hf_sd.items()}
    spec = spec_from_hf_config(cfg)
    return spec, convert_state_dict(hf_sd, tie=spec.output.tie_embeddings), cfg
