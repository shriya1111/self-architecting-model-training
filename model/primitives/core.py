"""Independently validated computational primitives.

Numerics follow the Qwen3 reference implementation so that the original model
can be reconstructed exactly (RMSNorm in fp32, rotate-half RoPE, QK-norm, GQA).
Activation functions are fixed: SiLU inside SwiGLU.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        h = x.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * h.to(dtype)


def rope_cos_sin(positions: torch.Tensor, head_dim: int, theta: float, dtype, device):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.int64, device=device).float() / head_dim))
    freqs = positions.float()[:, None] * inv_freq[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, hd); cos/sin: (T, hd)
    return x * cos[None, None] + _rotate_half(x) * sin[None, None]


class KVCache:
    """Key/value cache keyed by (node id, iteration) so recurrent steps never collide."""

    def __init__(self):
        self.store: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]] = {}
        self.seen_tokens = 0

    def get(self, key):
        return self.store.get(key)

    def set(self, key, k, v):
        self.store[key] = (k, v)


class Attention(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, num_kv_heads: int, head_dim: int,
                 rope_theta: float, norm_eps: float):
        super().__init__()
        self.h, self.hkv, self.hd = num_heads, num_kv_heads, head_dim
        self.rope_theta = rope_theta
        self.q_proj = nn.Linear(hidden_dim, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_dim, bias=False)
        self.q_norm = RMSNorm(head_dim, norm_eps)
        self.k_norm = RMSNorm(head_dim, norm_eps)

    def forward(self, x: torch.Tensor, positions: torch.Tensor,
                cache: Optional[KVCache] = None, cache_key=None) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(B, T, self.h, self.hd)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(B, T, self.hkv, self.hd)).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.hkv, self.hd).transpose(1, 2)
        cos, sin = rope_cos_sin(positions, self.hd, self.rope_theta, q.dtype, x.device)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        past = 0
        if cache is not None:
            prev = cache.get(cache_key)
            if prev is not None:
                past = prev[0].shape[2]
                k = torch.cat([prev[0], k], dim=2)
                v = torch.cat([prev[1], v], dim=2)
            cache.set(cache_key, k, v)
        rep = self.h // self.hkv
        if rep > 1:
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        S = k.shape[2]
        if past == 0 and S == T:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.hd ** -0.5)
        else:
            qpos = torch.arange(past, past + T, device=x.device)[:, None]
            kpos = torch.arange(S, device=x.device)[None, :]
            mask = kpos <= qpos
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=self.hd ** -0.5)
        out = out.transpose(1, 2).reshape(B, T, self.h * self.hd)
        return self.o_proj(out)


class SwiGLU(nn.Module):
    def __init__(self, hidden_dim: int, intermediate_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.up_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.down_proj = nn.Linear(intermediate_dim, hidden_dim, bias=False)

    def hidden(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(self.gate_proj(x)) * self.up_proj(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.hidden(x))


def identity_like_(weight: torch.Tensor) -> torch.Tensor:
    """Slice-and-pad identity for an (out, in) matrix: copies min(out,in) dims."""
    with torch.no_grad():
        weight.zero_()
        m = min(weight.shape)
        weight[:m, :m] = torch.eye(m, dtype=weight.dtype, device=weight.device)
    return weight


class Projection(nn.Module):
    """Residual-boundary projection between streams of different widths."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim, bias=False)
        identity_like_(self.proj.weight)

    def forward(self, x):
        return self.proj(x)


class Merge(nn.Module):
    """Combine several (already width-matched) streams.

    add       sum of inputs
    weighted  learnable scalar per input (default init [1, 0, 0, ...]: exact)
    gated     x0 + sum_i alpha_i * sigmoid(G_i x_i) * (x_i - x0), alpha init 0: exact
    concat    Linear([x0, x1, ...]) initialised to select x0: exact
    """

    def __init__(self, kind: str, n_inputs: int, dim: int, init_weights=None):
        super().__init__()
        self.kind, self.n = kind, n_inputs
        if kind == "weighted":
            w = init_weights if init_weights is not None else [1.0] + [0.0] * (n_inputs - 1)
            self.weights = nn.Parameter(torch.tensor(w, dtype=torch.float32))
        elif kind == "gated":
            self.gates = nn.ModuleList(nn.Linear(dim, dim) for _ in range(n_inputs - 1))
            for g in self.gates:
                nn.init.zeros_(g.weight)
                nn.init.zeros_(g.bias)
            self.alpha = nn.Parameter(torch.zeros(n_inputs - 1))
        elif kind == "concat" and n_inputs > 1:
            self.proj = nn.Linear(n_inputs * dim, dim, bias=False)
            identity_like_(self.proj.weight)

    def forward(self, xs: list[torch.Tensor]) -> torch.Tensor:
        if len(xs) == 1:
            if self.kind == "weighted":
                return self.weights[0].to(xs[0].dtype) * xs[0]
            return xs[0]
        if self.kind == "add":
            return torch.stack(xs, 0).sum(0)
        if self.kind == "weighted":
            w = self.weights.to(xs[0].dtype)
            return sum(w[i] * x for i, x in enumerate(xs))
        if self.kind == "gated":
            x0 = xs[0]
            out = x0
            for i, x in enumerate(xs[1:]):
                out = out + self.alpha[i].to(x.dtype) * torch.sigmoid(self.gates[i](x)) * (x - x0)
            return out
        if self.kind == "concat":
            return self.proj(torch.cat(xs, dim=-1))
        raise ValueError(self.kind)
