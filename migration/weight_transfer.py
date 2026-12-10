"""Shared machinery for weight migration.

Every migration returns a MigrationResult with:
  label       "exact"       function-preserving (verified by tests),
              "approximate" meaningful transfer, needs healing,
              "retrain"     little transferable structure: high-risk candidate.
  index_maps  for tensors whose rows/columns were re-indexed, so optimizer
              state can follow the weights (see optimizer_transfer.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch

from model.architecture_spec import ArchitectureSpec
from model.graph_model import GraphModel

LABEL_ORDER = {"exact": 0, "approximate": 1, "retrain": 2}

# param name -> list over axes of index lists (None = identity on that axis).
# idx[j] = source index for new position j, or -1 for a freshly initialised slot.
IndexMap = dict[str, list[Optional[list[int]]]]


def worst(*labels: str) -> str:
    return max(labels, key=LABEL_ORDER.__getitem__)


@dataclass
class MigrationResult:
    spec: ArchitectureSpec
    state_dict: dict[str, torch.Tensor]
    label: str = "exact"
    notes: list[str] = field(default_factory=list)
    index_maps: IndexMap = field(default_factory=dict)
    renamed: dict[str, str] = field(default_factory=dict)  # new name -> old name
    stats: dict = field(default_factory=dict)

    def then(self, other: "MigrationResult") -> "MigrationResult":
        """Compose two migrations applied in sequence (self first)."""
        maps = dict(self.index_maps)
        for k, axes in other.index_maps.items():
            src = other.renamed.get(k, k)
            if src in self.index_maps:
                prev = self.index_maps[src]
                comp = []
                for ax, idx in enumerate(axes):
                    p = prev[ax] if ax < len(prev) else None
                    if idx is None:
                        comp.append(p)
                    elif p is None:
                        comp.append(idx)
                    else:
                        comp.append([p[i] if i >= 0 else -1 for i in idx])
                maps[k] = comp
            else:
                maps[k] = axes
        renamed = {k: self.renamed.get(v, v) for k, v in other.renamed.items()}
        for k, v in self.renamed.items():
            renamed.setdefault(k, v)
        return MigrationResult(other.spec, other.state_dict, worst(self.label, other.label),
                               self.notes + other.notes, maps, renamed)


def fresh_state(spec: ArchitectureSpec, seed: int = 0, std: float = 0.02) -> dict[str, torch.Tensor]:
    g = torch.random.get_rng_state()
    torch.manual_seed(seed)
    try:
        m = GraphModel(spec)
    finally:
        torch.random.set_rng_state(g)
    return {k: v.detach().clone() for k, v in m.state_dict().items()}


def clone_sd(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in sd.items()}


def overlap_copy(dst: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    sl = tuple(slice(0, min(a, b)) for a, b in zip(dst.shape, src.shape))
    dst[sl] = src[sl].to(dst.dtype)
    return dst


def generic_transfer(old_spec: ArchitectureSpec, old_sd: dict[str, torch.Tensor],
                     new_spec: ArchitectureSpec, seed: int = 0,
                     donors: Optional[dict[str, dict[str, torch.Tensor]]] = None) -> MigrationResult:
    """Fallback for radical redesigns and crossover.

    Same-name, same-shape tensors are copied; same-name different-shape tensors
    are copied on their overlapping slice; blocks that are new get zero output
    projections so they start as identity on the residual stream.
    `donors` maps a node id to an alternative state dict to take its weights from.
    """
    new_sd = fresh_state(new_spec, seed)
    old_nodes = set(old_spec.node_ids())
    copied = partial = fresh = 0
    copied_params = total_params = 0
    for k, v in new_sd.items():
        total_params += v.numel()
        src_sd = old_sd
        if donors and k.startswith("blocks."):
            nid = k.split(".")[1].split("__it")[0]
            if nid in donors:
                src_sd = donors[nid]
        if k in src_sd:
            s = src_sd[k]
            if s.shape == v.shape:
                new_sd[k] = s.detach().clone().to(v.dtype)
                copied += 1
                copied_params += v.numel()
            else:
                overlap_copy(new_sd[k], s)
                partial += 1
                copied_params += min(v.numel(), s.numel())
        else:
            fresh += 1
            if k.startswith("blocks."):
                nid = k.split(".")[1].split("__it")[0]
                if nid not in old_nodes and (k.endswith("o_proj.weight") or k.endswith("down_proj.weight")):
                    new_sd[k].zero_()
    frac = copied_params / max(total_params, 1)
    label = "approximate" if frac >= 0.5 else "retrain"
    if partial == 0 and fresh == 0 and old_spec.fingerprint() == new_spec.fingerprint():
        label = "exact"
    return MigrationResult(new_spec, new_sd, label,
                           [f"generic transfer: {copied} copied, {partial} partial, {fresh} fresh tensors; "
                            f"{frac:.1%} of parameters transferred"],
                           stats={"transferred_fraction": frac})
