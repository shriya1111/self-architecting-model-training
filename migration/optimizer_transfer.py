"""Carry AdamW state across a migration.

Optimizer state is handled by parameter *name* so it survives graph changes:
unchanged tensors keep their moments; re-indexed tensors (pruned / widened)
follow their index maps; new slices and new tensors start with zero moments.
"""
from __future__ import annotations

from typing import Optional

import torch

from .weight_transfer import IndexMap


def named_optimizer_state(model: torch.nn.Module, opt: torch.optim.Optimizer) -> dict:
    by_id = {id(p): n for n, p in model.named_parameters()}
    out = {}
    for p, st in opt.state.items():
        n = by_id.get(id(p))
        if n is not None and st:
            out[n] = {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in st.items()}
    return out


def load_named_optimizer_state(model: torch.nn.Module, opt: torch.optim.Optimizer, named: dict) -> int:
    params = dict(model.named_parameters())
    n_loaded = 0
    for n, st in named.items():
        p = params.get(n)
        if p is None:
            continue
        if st["exp_avg"].shape != p.shape:
            raise ValueError(f"optimizer state shape mismatch for {n}")
        opt.state[p] = {k: (v.to(p.device) if torch.is_tensor(v) else v) for k, v in st.items()}
        n_loaded += 1
    return n_loaded


def _gather(t: torch.Tensor, axes: list[Optional[list[int]]], new_shape) -> torch.Tensor:
    out = t
    for ax, idx in enumerate(axes):
        if idx is None:
            continue
        shape = list(out.shape)
        shape[ax] = len(idx)
        res = torch.zeros(shape, dtype=out.dtype, device=out.device)
        src = torch.tensor([i for i in idx if i >= 0], dtype=torch.long, device=out.device)
        dst = torch.tensor([j for j, i in enumerate(idx) if i >= 0], dtype=torch.long, device=out.device)
        if len(src):
            res.index_copy_(ax, dst, out.index_select(ax, src))
        out = res
    if tuple(out.shape) != tuple(new_shape):
        raise ValueError("index map does not produce the new shape")
    return out


def transfer_optimizer_state(old_named: dict, new_state_dict: dict, index_maps: IndexMap,
                             renamed: Optional[dict] = None) -> tuple[dict, dict]:
    """Return (new named state, report). Only parameters present in new_state_dict are kept."""
    renamed = renamed or {}
    new_named, report = {}, {"kept": 0, "reindexed": 0, "fresh": 0}
    for name, tensor in new_state_dict.items():
        src = renamed.get(name, name)
        st = old_named.get(src)
        if st is None:
            report["fresh"] += 1
            continue
        if name in index_maps:
            new_named[name] = {
                "step": st["step"],
                "exp_avg": _gather(st["exp_avg"], index_maps[name], tensor.shape),
                "exp_avg_sq": _gather(st["exp_avg_sq"], index_maps[name], tensor.shape),
            }
            report["reindexed"] += 1
        elif st["exp_avg"].shape == tensor.shape:
            new_named[name] = st
            report["kept"] += 1
        else:
            report["fresh"] += 1  # shape changed without a map: start fresh (safe)
    return new_named, report
