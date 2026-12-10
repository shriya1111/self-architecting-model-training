"""MLP width and hidden (residual stream) width migrations."""
from __future__ import annotations

import math
from typing import Optional, Sequence

import torch

from model.architecture_spec import ArchitectureSpec
from model.graph_model import edge_key
from .weight_transfer import MigrationResult, clone_sd


# ---------------------------------------------------------------------------
# MLP intermediate width
# ---------------------------------------------------------------------------

def mlp_owner(spec: ArchitectureSpec, node_id: str) -> str:
    n = spec.node(node_id)
    if not n.has_mlp:
        raise ValueError(f"{node_id} has no MLP")
    return n.share_with or node_id


def _mlp_keys(spec: ArchitectureSpec, owner: str) -> list[str]:
    """All parameter prefixes holding this node's MLP (unshared loop copies too)."""
    prefixes = [f"blocks.{owner}.mlp"]
    loop = spec.loop_of(owner)
    if loop is not None and not loop.share_weights:
        prefixes += [f"blocks.{owner}__it{i}.mlp" for i in range(1, loop.iterations)]
    return prefixes


def neuron_importance(sd: dict, prefix: str) -> torch.Tensor:
    """Cheap static importance: product of row/column norms."""
    g = sd[f"{prefix}.gate_proj.weight"].float().norm(dim=1)
    u = sd[f"{prefix}.up_proj.weight"].float().norm(dim=1)
    d = sd[f"{prefix}.down_proj.weight"].float().norm(dim=0)
    return g * u * d


@torch.no_grad()
def activation_importance(model, batches) -> dict[str, torch.Tensor]:
    """Data-driven neuron importance: E|h_j| * ||down[:, j]|| on a few real batches.

    Better than weight norms alone; candidates are still validated by healing.
    """
    sums: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}

    def probe(nid, it, kind, t):
        if kind == "mlp_hidden":
            owner = model.spec.node(nid).share_with or nid
            v = t.detach().float().abs().mean(dim=(0, 1)).cpu()
            sums[owner] = sums.get(owner, 0) + v
            counts[owner] = counts.get(owner, 0) + 1

    model.eval()
    for x in batches:
        model(x, probe=probe)
    out = {}
    for owner, total in sums.items():
        d = model.blocks[owner].mlp.down_proj.weight.detach().float().norm(dim=0).cpu()
        out[owner] = total / counts[owner] * d
    return out


def widen_mlp(spec: ArchitectureSpec, sd: dict, node_id: str, new_width: int,
              method: str = "duplicate", importance: Optional[torch.Tensor] = None,
              seed: int = 0, std: float = 0.02) -> MigrationResult:
    owner = mlp_owner(spec, node_id)
    old_w = spec.node(owner).intermediate_dim
    if new_width <= old_w:
        raise ValueError("widen_mlp needs a larger width")
    add = new_width - old_w
    new_spec = spec.copy_spec()
    for n in new_spec.nodes:
        if n.id == owner or n.share_with == owner:
            n.intermediate_dim = new_width
    out = clone_sd(sd)
    gen = torch.Generator().manual_seed(seed)
    maps = {}
    for prefix in _mlp_keys(spec, owner):
        G, U, D = (sd[f"{prefix}.{k}_proj.weight"] for k in ("gate", "up", "down"))
        if method == "duplicate":
            imp = importance if importance is not None else neuron_importance(sd, prefix)
            src = torch.topk(imp, add).indices if add <= old_w else torch.arange(add) % old_w
            G2 = torch.cat([G, G[src]], 0)
            U2 = torch.cat([U, U[src]], 0)
            D2 = torch.cat([D, torch.zeros(D.shape[0], add, dtype=D.dtype)], 1)
            # Split each duplicated neuron's output column into random positive
            # shares summing to one: exact function, and the unequal shares give
            # the copies different gradients so they can diverge (symmetry breaking).
            src_list = src.tolist()
            copies: dict[int, list[int]] = {}
            for j, s_ in enumerate(src_list):
                copies.setdefault(s_, []).append(old_w + j)
            for s_, cols in copies.items():
                w = 0.3 + 0.4 * torch.rand(len(cols) + 1, generator=gen)
                w = (w / w.sum()).to(D.dtype)
                D2[:, s_] = D[:, s_] * w[0]
                for k_, col in enumerate(cols):
                    D2[:, col] = D[:, s_] * w[k_ + 1]
            idx_new = list(range(old_w)) + [-1] * add  # optimizer: copies start fresh
            note = f"{node_id}: MLP {old_w}->{new_width} by duplicating {add} neurons (exact)"
        elif method == "zero":
            G2 = torch.cat([G, torch.randn(add, G.shape[1], generator=gen).to(G.dtype) * std], 0)
            U2 = torch.cat([U, torch.randn(add, U.shape[1], generator=gen).to(U.dtype) * std], 0)
            D2 = torch.cat([D, torch.zeros(D.shape[0], add, dtype=D.dtype)], 1)
            idx_new = list(range(old_w)) + [-1] * add
            note = f"{node_id}: MLP {old_w}->{new_width} with zero-output neurons (exact)"
        else:
            raise ValueError(method)
        out[f"{prefix}.gate_proj.weight"], out[f"{prefix}.up_proj.weight"] = G2, U2
        out[f"{prefix}.down_proj.weight"] = D2
        maps[f"{prefix}.gate_proj.weight"] = [idx_new, None]
        maps[f"{prefix}.up_proj.weight"] = [idx_new, None]
        maps[f"{prefix}.down_proj.weight"] = [None, idx_new]
    return MigrationResult(new_spec, out, "exact", [note], maps)


def shrink_mlp(spec: ArchitectureSpec, sd: dict, node_id: str, new_width: int,
               importance: Optional[torch.Tensor] = None) -> MigrationResult:
    owner = mlp_owner(spec, node_id)
    old_w = spec.node(owner).intermediate_dim
    if new_width >= old_w:
        raise ValueError("shrink_mlp needs a smaller width")
    new_spec = spec.copy_spec()
    for n in new_spec.nodes:
        if n.id == owner or n.share_with == owner:
            n.intermediate_dim = new_width
    out = clone_sd(sd)
    maps = {}
    for prefix in _mlp_keys(spec, owner):
        imp = importance if importance is not None else neuron_importance(sd, prefix)
        keep = torch.topk(imp, new_width).indices.sort().values
        out[f"{prefix}.gate_proj.weight"] = sd[f"{prefix}.gate_proj.weight"][keep].clone()
        out[f"{prefix}.up_proj.weight"] = sd[f"{prefix}.up_proj.weight"][keep].clone()
        out[f"{prefix}.down_proj.weight"] = sd[f"{prefix}.down_proj.weight"][:, keep].clone()
        k = keep.tolist()
        maps[f"{prefix}.gate_proj.weight"] = [k, None]
        maps[f"{prefix}.up_proj.weight"] = [k, None]
        maps[f"{prefix}.down_proj.weight"] = [None, k]
    return MigrationResult(new_spec, out, "approximate",
                           [f"{node_id}: MLP {old_w}->{new_width} by importance pruning"], maps)


def set_mlp_width(spec, sd, node_id, new_width, **kw) -> MigrationResult:
    old = spec.node(mlp_owner(spec, node_id)).intermediate_dim
    imp = kw.get("importance")
    if imp is not None and imp.numel() != old:
        kw["importance"] = None  # scores describe a different width: fall back to static scores
    if new_width == old:
        return MigrationResult(spec.copy_spec(), clone_sd(sd), "exact", [f"{node_id}: width unchanged"])
    if new_width > old:
        return widen_mlp(spec, sd, node_id, new_width, **kw)
    kw.pop("method", None)
    kw.pop("seed", None)
    return shrink_mlp(spec, sd, node_id, new_width, **kw)


def redistribute_mlp(spec, sd, widths: dict[str, int], importance: Optional[dict] = None, **kw) -> MigrationResult:
    """Set several MLP widths at once (e.g. move capacity between layers)."""
    res = MigrationResult(spec.copy_spec(), clone_sd(sd), "exact", [])
    for nid, w in widths.items():
        imp = (importance or {}).get(mlp_owner(spec, nid))
        res = res.then(set_mlp_width(res.spec, res.state_dict, nid, w, importance=imp, **kw))
    return res


# ---------------------------------------------------------------------------
# Hidden (residual stream) width of a region of nodes
# ---------------------------------------------------------------------------

def _resize_axis(t: torch.Tensor, axis: int, idx: list[int], fill: float = 0.0) -> torch.Tensor:
    """New tensor whose position j along `axis` is t[idx[j]] (or `fill` if idx[j] == -1)."""
    shape = list(t.shape)
    shape[axis] = len(idx)
    out = torch.full(shape, fill, dtype=t.dtype)
    src = torch.tensor([i for i in idx if i >= 0], dtype=torch.long)
    dst = torch.tensor([j for j, i in enumerate(idx) if i >= 0], dtype=torch.long)
    if len(src):
        out.index_copy_(axis, dst, t.index_select(axis, src))
    return out


def dim_importance(sd: dict, spec: ArchitectureSpec, region: Sequence[str]) -> torch.Tensor:
    """Static importance of each residual dimension in a region."""
    d = spec.node(region[0]).hidden_dim
    score = torch.zeros(d)
    for nid in region:
        owner = spec.node(nid).share_with or nid
        n = spec.node(owner)
        p = f"blocks.{owner}"
        if n.has_attention:
            score += sd[f"{p}.attn.q_proj.weight"].float().norm(dim=0) * sd[f"{p}.attn_norm.weight"].float().abs()
            score += sd[f"{p}.attn.o_proj.weight"].float().norm(dim=1)
        if n.has_mlp:
            score += sd[f"{p}.mlp.up_proj.weight"].float().norm(dim=0) * sd[f"{p}.mlp_norm.weight"].float().abs()
            score += sd[f"{p}.mlp.down_proj.weight"].float().norm(dim=1)
    return score


def change_hidden_dim(spec: ArchitectureSpec, sd: dict, region: Sequence[str], new_dim: int,
                      keep_idx: Optional[list[int]] = None) -> MigrationResult:
    """Give a set of nodes a new residual-stream width.

    Expansion pads the stream with zeros and rescales RMSNorm weights by
    sqrt(d/d'), which is exact up to the norm epsilon. Compression keeps a
    subset of dimensions (approximate). Boundary projections are created or
    resized so neighbouring nodes keep their own widths.
    """
    region = list(region)
    region_set = set(region)
    dims = {spec.node(n).hidden_dim for n in region}
    if len(dims) != 1:
        raise ValueError("all nodes in a region must currently share one hidden_dim")
    d = dims.pop()
    if new_dim == d:
        return MigrationResult(spec.copy_spec(), clone_sd(sd), "exact", ["hidden dim unchanged"])
    for nid in region:
        sw = spec.node(nid).share_with
        if sw and sw not in region_set:
            raise ValueError(f"{nid} shares weights with {sw}, which must be in the same region")
        for other in spec.nodes:
            if other.share_with == nid and other.id not in region_set:
                raise ValueError(f"{other.id} shares weights with {nid}; include it in the region")
    expand = new_dim > d
    if expand:
        idx = list(range(d)) + [-1] * (new_dim - d)
    else:
        if keep_idx is None:
            keep_idx = torch.topk(dim_importance(sd, spec, region), new_dim).indices.sort().values.tolist()
        if len(keep_idx) != new_dim:
            raise ValueError("keep_idx must have new_dim entries")
        idx = list(keep_idx)

    new_spec = spec.copy_spec()
    for n in new_spec.nodes:
        if n.id in region_set:
            n.hidden_dim = new_dim
    out = clone_sd(sd)
    maps: dict = {}
    norm_scale = math.sqrt(d / new_dim) if expand else 1.0

    def resize(key, axes_idx, fill=0.0):
        t = out[key]
        for ax, ix in enumerate(axes_idx):
            if ix is not None:
                t = _resize_axis(t, ax, ix, fill)
        out[key] = t
        maps[key] = list(axes_idx)

    for nid in region:
        if spec.node(nid).share_with:
            continue
        loop = spec.loop_of(nid)
        prefixes = [f"blocks.{nid}"]
        if loop is not None and not loop.share_weights:
            prefixes += [f"blocks.{nid}__it{i}" for i in range(1, loop.iterations)]
        n = spec.node(nid)
        for p in prefixes:
            if n.has_attention:
                for k in ("q_proj", "k_proj", "v_proj"):
                    resize(f"{p}.attn.{k}.weight", [None, idx])
                resize(f"{p}.attn.o_proj.weight", [idx, None])
                w = out[f"{p}.attn_norm.weight"]
                resize(f"{p}.attn_norm.weight", [idx], fill=float(w.float().mean()))
                out[f"{p}.attn_norm.weight"] = out[f"{p}.attn_norm.weight"] * norm_scale
            if n.has_mlp:
                resize(f"{p}.mlp.gate_proj.weight", [None, idx])
                resize(f"{p}.mlp.up_proj.weight", [None, idx])
                resize(f"{p}.mlp.down_proj.weight", [idx, None])
                w = out[f"{p}.mlp_norm.weight"]
                resize(f"{p}.mlp_norm.weight", [idx], fill=float(w.float().mean()))
                out[f"{p}.mlp_norm.weight"] = out[f"{p}.mlp_norm.weight"] * norm_scale

    # boundary projections ---------------------------------------------------
    approx = not expand
    for c in spec.connections:
        dst_in = c.to in region_set
        for s in c.from_:
            src_in = s in region_set
            if dst_in == src_in:  # both inside (same width) or both outside (unchanged)
                continue
            old_src_dim = spec.stream_dim(s)
            old_dst_dim = spec.stream_dim(c.to)
            new_src_dim = new_dim if src_in else old_src_dim
            new_dst_dim = new_dim if dst_in else old_dst_dim
            k = f"edges.{edge_key(s, c.to)}.proj.weight"
            if k in sd:
                W = sd[k]
                W = _resize_axis(W, 0, idx) if dst_in else W
                W = _resize_axis(W, 1, idx) if src_in else W
            else:
                # previously identity (equal dims): build selection/padding matrix
                W = torch.zeros(new_dst_dim, new_src_dim, dtype=next(iter(sd.values())).dtype)
                if dst_in:   # outside(d) -> region(new): row j copies input idx[j]
                    for j, i in enumerate(idx):
                        if i >= 0:
                            W[j, i] = 1.0
                else:        # region(new) -> outside(d): output idx[j] <- input j
                    for j, i in enumerate(idx):
                        if i >= 0:
                            W[i, j] = 1.0
            eye = torch.eye(new_dst_dim, dtype=W.dtype) if new_src_dim == new_dst_dim else None
            live_cols = [j for j, i in enumerate(idx) if i >= 0] if (src_in and expand) else None
            if eye is not None and (torch.equal(W, eye) or (
                    live_cols is not None and torch.equal(W[:, live_cols], eye[:, live_cols]))):
                # identity on every dimension that currently carries signal (new source
                # dimensions are still all-zero), so dropping the projection is exact
                out.pop(k, None)
            else:
                if new_src_dim == new_dst_dim:
                    # keep the (non-identity) square projection explicitly in the spec
                    nc = new_spec.inputs_of(c.to)
                    nc.projection = True
                out[k] = W
                maps.pop(k, None)

    # connections that now carry explicit projections need one for every input
    for nc in new_spec.connections:
        if nc.projection:
            for s in nc.from_:
                k = f"edges.{edge_key(s, nc.to)}.proj.weight"
                if k not in out:
                    sdim, ddim = new_spec.stream_dim(s), new_spec.stream_dim(nc.to)
                    W = torch.zeros(ddim, sdim, dtype=next(iter(sd.values())).dtype)
                    m = min(sdim, ddim)
                    W[:m, :m] = torch.eye(m, dtype=W.dtype)
                    out[k] = W

    # merges whose parameters depend on width
    for c in spec.connections:
        if c.to in region_set and len(c.from_) > 1:
            if c.merge == "gated":
                for gi in range(len(c.from_) - 1):
                    resize(f"merges.{c.to}.gates.{gi}.weight", [idx, idx])
                    resize(f"merges.{c.to}.gates.{gi}.bias", [idx])
            elif c.merge == "concat":
                n_in = len(c.from_)
                k = f"merges.{c.to}.proj.weight"
                W = out[k]
                cols = []
                for b in range(n_in):
                    cols += [b * d + i if i >= 0 else -1 for i in idx]
                out[k] = _resize_axis(_resize_axis(W, 0, idx), 1, cols)
                maps[k] = [idx, cols]

    # output projection (tied embeddings, FIX 7)
    if spec.output.source in region_set and spec.output.tie_embeddings:
        E = spec.embedding.dim
        k = "out_proj.proj.weight"
        if k in sd:
            W = _resize_axis(sd[k], 1, idx)
        else:
            W = torch.zeros(E, new_dim, dtype=next(iter(sd.values())).dtype)
            for j, i in enumerate(idx):
                if i >= 0:
                    W[i, j] = 1.0
        if new_dim == E and torch.equal(W, torch.eye(E, dtype=W.dtype)):
            out.pop(k, None)
        else:
            out[k] = W
    elif spec.output.source in region_set:
        resize("lm_head.weight", [None, idx])
        resize("norm.weight", [idx], fill=1.0)
        out["norm.weight"] = out["norm.weight"] * norm_scale

    label = "approximate" if approx else "exact"
    return MigrationResult(new_spec, out, label,
                           [f"hidden dim {d}->{new_dim} for {region} ({'pad+rescale' if expand else 'select dims'})"],
                           maps)
