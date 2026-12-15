"""Layer, loop, sharing and connectivity migrations."""
from __future__ import annotations

from typing import Optional, Sequence

import torch

from model.architecture_spec import ArchitectureSpec, ConnectionSpec, NodeSpec
from model.graph_model import edge_key, loop_key
from model.graph_validator import validate, ResourceLimits
from .weight_transfer import MigrationResult, fresh_state

_LOOSE = ResourceLimits(max_iterations=8, dim_multiple=1)


def _assemble(new_spec: ArchitectureSpec, old_sd: dict, renames: Optional[dict] = None,
              zero_output_nodes: Sequence[str] = (), overrides: Optional[dict] = None,
              seed: int = 0) -> tuple[dict, dict]:
    """Build the new state dict: old tensors by (possibly renamed) key, fresh otherwise."""
    validate(new_spec, _LOOSE)
    renames = renames or {}
    overrides = overrides or {}
    sd = fresh_state(new_spec, seed)
    used_renames = {}
    for k, v in sd.items():
        if k in overrides:
            sd[k] = overrides[k].detach().clone().to(v.dtype)
            continue
        src = renames.get(k, k)
        if src in old_sd and old_sd[src].shape == v.shape:
            sd[k] = old_sd[src].detach().clone()
            if src != k:
                used_renames[k] = src
        else:
            nid = k.split(".")[1].split("__it")[0] if k.startswith("blocks.") else None
            if nid in zero_output_nodes and (k.endswith("o_proj.weight") or k.endswith("down_proj.weight")):
                sd[k] = torch.zeros_like(v)
    return sd, used_renames


def _node_from_template(spec: ArchitectureSpec, new_id: str, hidden_dim: int, type_: str,
                        template: Optional[str] = None, **kw) -> NodeSpec:
    tmpl = None
    if template and template != "embedding":
        tmpl = spec.node(template)
    if tmpl is None or (type_ != "mlp" and not tmpl.has_attention) or (type_ != "attention" and not tmpl.has_mlp):
        for n in spec.nodes:
            if n.has_attention and n.has_mlp:
                tmpl = n
                break
    fields = dict(id=new_id, type=type_, hidden_dim=hidden_dim, head_dim=tmpl.head_dim,
                  rope_theta=tmpl.rope_theta, norm_eps=tmpl.norm_eps)
    if type_ in ("transformer", "attention"):
        fields["num_heads"] = kw.get("num_heads") or tmpl.num_heads
        fields["num_kv_heads"] = kw.get("num_kv_heads") or tmpl.num_kv_heads
    if type_ in ("transformer", "mlp"):
        fields["intermediate_dim"] = kw.get("intermediate_dim") or tmpl.intermediate_dim
    return NodeSpec(**fields)


def _insert_node_after(spec: ArchitectureSpec, node: NodeSpec, after: str) -> None:
    ids = spec.node_ids()
    pos = ids.index(after) + 1 if after in ids else 0
    spec.nodes.insert(pos, node)


# ---------------------------------------------------------------------------
# layers
# ---------------------------------------------------------------------------

def insert_block(spec, sd, after: str, new_id: str, type_: str = "transformer", seed: int = 0,
                 copy_from: Optional[str] = None, **dims) -> MigrationResult:
    """Insert a residual block after `after`. Zero output projections: exact identity.

    With copy_from, the new block starts as a copy of that block (approximate).
    """
    if new_id in spec.node_ids():
        raise ValueError(f"{new_id} already exists")
    new = spec.copy_spec()
    hd = new.stream_dim(after)
    if copy_from:
        node = new.node(copy_from).model_copy(update={"id": new_id, "share_with": None})
        if node.hidden_dim != hd:
            raise ValueError("copied block must match the stream width")
    else:
        node = _node_from_template(new, new_id, hd, type_, template=after, **dims)
    for c in new.connections:
        c.from_ = [new_id if s == after else s for s in c.from_]
    new.connections.append(ConnectionSpec(**{"from": [after], "to": new_id}))
    if new.output.source == after:
        new.output.source = new_id
    loop = new.loop_of(after) if after != "embedding" else None
    if loop is not None and loop.blocks[-1] != after:
        loop.blocks.insert(loop.blocks.index(after) + 1, new_id)  # grows the loop body
    _insert_node_after(new, node, after)
    renames = {}
    for c in spec.consumers_of(after):  # edges after -> X become new -> X
        renames[f"edges.{edge_key(new_id, c.to)}.proj.weight"] = f"edges.{edge_key(after, c.to)}.proj.weight"
    overrides = {}
    if copy_from:
        for k, v in sd.items():
            pre = f"blocks.{copy_from}."
            if k.startswith(pre):
                overrides[f"blocks.{new_id}." + k[len(pre):]] = v
    out, _ = _assemble(new, sd, renames, zero_output_nodes=[] if copy_from else [new_id],
                       overrides=overrides, seed=seed)
    label = "approximate" if copy_from else "exact"
    what = f"duplicate of {copy_from}" if copy_from else f"identity {type_} block"
    return MigrationResult(new, out, label, [f"inserted {new_id} after {after} ({what})"])


def duplicate_block(spec, sd, node_id: str, new_id: str, seed: int = 0) -> MigrationResult:
    return insert_block(spec, sd, node_id, new_id, copy_from=node_id, seed=seed)


def remove_block(spec, sd, node_id: str, seed: int = 0) -> MigrationResult:
    c_in = spec.inputs_of(node_id)
    if len(c_in.from_) != 1:
        raise ValueError(f"{node_id} has several inputs; remove extra connections first")
    for n in spec.nodes:
        if n.share_with == node_id:
            raise ValueError(f"{n.id} shares weights with {node_id}")
    s = c_in.from_[0]
    new = spec.copy_spec()
    new.nodes = [n for n in new.nodes if n.id != node_id]
    new.connections = [c for c in new.connections if c.to != node_id]
    renames = {}
    for c in new.connections:
        if node_id in c.from_:
            if s in c.from_:
                raise ValueError(f"removing {node_id} would duplicate input {s} into {c.to}")
            c.from_ = [s if x == node_id else x for x in c.from_]
            renames[f"edges.{edge_key(s, c.to)}.proj.weight"] = f"edges.{edge_key(node_id, c.to)}.proj.weight"
    if new.output.source == node_id:
        new.output.source = s
    for r in list(new.recurrence):
        if node_id in r.blocks:
            old_key = loop_key(r)
            r.blocks.remove(node_id)
            if not r.blocks:
                new.recurrence.remove(r)
            else:
                renames[f"reinject.{loop_key(r)}"] = f"reinject.{old_key}"
    out, _ = _assemble(new, sd, renames, seed=seed)
    return MigrationResult(new, out, "approximate", [f"removed {node_id}"])


def swap_adjacent(spec, sd, a: str, b: str, seed: int = 0) -> MigrationResult:
    """Reorder a -> b into b -> a (both must be a simple sequential pair)."""
    cb = spec.inputs_of(b)
    if cb.from_ != [a] or [c.to for c in spec.consumers_of(a)] != [b]:
        raise ValueError(f"{a} -> {b} is not a simple sequential pair")
    if spec.node(a).hidden_dim != spec.node(b).hidden_dim:
        raise ValueError("swapped blocks must share a width")
    if spec.loop_of(a) or spec.loop_of(b):
        raise ValueError("cannot reorder blocks inside loops")
    new = spec.copy_spec()
    ca = new.inputs_of(a)
    cbn = new.inputs_of(b)
    a_sources, a_merge, a_w = list(ca.from_), ca.merge, ca.init_weights
    renames = {}
    for c in new.connections:
        if c.to != b and b in c.from_:
            c.from_ = [a if x == b else x for x in c.from_]
            renames[f"edges.{edge_key(a, c.to)}.proj.weight"] = f"edges.{edge_key(b, c.to)}.proj.weight"
    cbn.from_, cbn.merge, cbn.init_weights = a_sources, a_merge, a_w
    ca.from_, ca.merge, ca.init_weights = [b], "add", None
    for s in a_sources:
        renames[f"edges.{edge_key(s, b)}.proj.weight"] = f"edges.{edge_key(s, a)}.proj.weight"
    for k in sd:
        if k.startswith(f"merges.{a}."):
            renames[f"merges.{b}." + k[len(f'merges.{a}.'):]] = k
    if new.output.source == b:
        new.output.source = a
    ia, ib = new.node_ids().index(a), new.node_ids().index(b)
    new.nodes[ia], new.nodes[ib] = new.nodes[ib], new.nodes[ia]
    out, _ = _assemble(new, sd, renames, seed=seed)
    return MigrationResult(new, out, "approximate", [f"reordered {a} <-> {b}"])


# ---------------------------------------------------------------------------
# recurrence
# ---------------------------------------------------------------------------

def make_loop_adaptive(spec, sd, first_block: str, iterations: Optional[int] = None,
                       halt_threshold: float = 0.99, ponder_cost: float = 0.001, seed: int = 0) -> MigrationResult:
    """Turn a fixed loop into an adaptive one (learned per-token halting, max `iterations`).

    The halting unit starts strongly biased against halting, so with the same maximum
    iterations the model's output is unchanged up to ~1e-4."""
    r0 = spec.loop_of(first_block)
    if r0 is None or r0.blocks[0] != first_block:
        raise ValueError(f"no loop starts at {first_block}")
    res = MigrationResult(spec.copy_spec(), dict(sd), "exact", [])
    if iterations and iterations != r0.iterations:
        res = set_loop_iterations(spec, sd, first_block, iterations, seed=seed)
    new = res.spec.copy_spec()
    r = new.loop_of(first_block)
    r.adaptive, r.halt_threshold, r.ponder_cost = True, halt_threshold, ponder_cost
    out, _ = _assemble(new, res.state_dict, seed=seed)
    return MigrationResult(new, out, "approximate",
                           res.notes + [f"loop at {first_block} made adaptive (max {r.iterations} passes, "
                                        f"halting threshold {halt_threshold}, ponder cost {ponder_cost})"])


def add_loop(spec, sd, blocks: list[str], iterations: int, share_weights: bool = True,
             reinject_input: bool = False, seed: int = 0, adaptive: bool = False, delta_gate: bool = False) -> MigrationResult:
    from model.architecture_spec import RecurrenceSpec
    new = spec.copy_spec()
    for b in blocks:
        if new.loop_of(b):
            raise ValueError(f"{b} is already in a loop")
    r = RecurrenceSpec(blocks=list(blocks), iterations=iterations, share_weights=share_weights,
                       reinject_input=reinject_input, adaptive=adaptive, delta_gate=delta_gate)
    new.recurrence.append(r)
    overrides = {}
    if not share_weights:
        for b in blocks:
            for it in range(1, iterations):
                for k, v in sd.items():
                    if k.startswith(f"blocks.{b}."):
                        overrides[f"blocks.{b}__it{it}." + k[len(f'blocks.{b}.'):]] = v
    out, _ = _assemble(new, sd, overrides=overrides, seed=seed)
    label = "exact" if iterations == 1 or delta_gate else "approximate"
    return MigrationResult(new, out, label,
                           [f"loop over {blocks} x{iterations} (share_weights={share_weights}, "
                            f"reinject={reinject_input}, adaptive={adaptive}) reusing pretrained weights"])


def set_loop_iterations(spec, sd, first_block: str, iterations: int, seed: int = 0) -> MigrationResult:
    new = spec.copy_spec()
    r = new.loop_of(first_block)
    if r is None or r.blocks[0] != first_block:
        raise ValueError(f"no loop starts at {first_block}")
    old_it = r.iterations
    r.iterations = iterations
    overrides = {}
    if not r.share_weights:
        for b in r.blocks:
            for it in range(old_it, iterations):
                for k, v in sd.items():
                    if k.startswith(f"blocks.{b}."):
                        overrides[f"blocks.{b}__it{it}." + k[len(f'blocks.{b}.'):]] = v
    out, _ = _assemble(new, sd, overrides=overrides, seed=seed)
    return MigrationResult(new, out, "approximate", [f"loop at {first_block}: {old_it} -> {iterations} iterations"])


def remove_loop(spec, sd, first_block: str, seed: int = 0) -> MigrationResult:
    new = spec.copy_spec()
    r = new.loop_of(first_block)
    if r is None:
        raise ValueError(f"no loop at {first_block}")
    new.recurrence.remove(r)
    out, _ = _assemble(new, sd, seed=seed)
    return MigrationResult(new, out, "exact" if r.iterations == 1 else "approximate",
                           [f"removed loop at {first_block}"])


# ---------------------------------------------------------------------------
# weight sharing
# ---------------------------------------------------------------------------

def share_weights(spec, sd, node_id: str, target: str, seed: int = 0) -> MigrationResult:
    """`node_id` reuses `target`'s weights. Sharing chains are resolved: if `target` itself
    shares X, node_id shares X; nodes that shared node_id follow it to the same owner. So
    a chain 12->13, 13->14, 14->15 ends with 12, 13 and 14 all reusing block_15's weights."""
    new = spec.copy_spec()
    owner = new.node(target).share_with or target
    if owner == node_id:
        raise ValueError(f"{target} already reuses {node_id}'s weights")
    notes = [f"{node_id} now reuses {owner}'s weights"]
    if owner != target:
        notes.append(f"({target} already reuses {owner}'s weights, so the chain resolves to {owner})")
    for n in new.nodes:
        if n.share_with == node_id:
            n.share_with = owner
            notes.append(f"{n.id}, which reused {node_id}'s weights, now reuses {owner}'s")
    new.node(node_id).share_with = owner
    out, _ = _assemble(new, sd, seed=seed)
    return MigrationResult(new, out, "approximate", notes)


def add_feedback(spec, sd, node_id: str, new_id: str, type_: str = "mlp", iterations: int = 2,
                 seed: int = 0, **dims) -> MigrationResult:
    """Self-feedback around `node_id`: y = f(x + g(y)), unrolled `iterations` passes.
    g (`new_id`) starts with zero output, so every pass reproduces the original block: exact."""
    from model.architecture_spec import FeedbackSpec
    if new_id in spec.node_ids():
        raise ValueError(f"{new_id} already exists")
    if spec.feedback_of(node_id):
        raise ValueError(f"{node_id} already has a feedback")
    new = spec.copy_spec()
    node = _node_from_template(new, new_id, new.node(node_id).hidden_dim, type_, template=node_id, **dims)
    loop = new.loop_of(node_id)   # keep a loop's blocks contiguous: g goes after the whole loop
    _insert_node_after(new, node, loop.blocks[-1] if loop else node_id)
    new.feedback.append(FeedbackSpec(node=node_id, via=new_id, iterations=iterations))
    out, _ = _assemble(new, sd, zero_output_nodes=[new_id], seed=seed)
    return MigrationResult(new, out, "exact",
                           [f"self-feedback on {node_id} through {type_} block {new_id}, {iterations} passes "
                            f"(g starts at zero: function unchanged)"])


def set_feedback_iterations(spec, sd, node_id: str, iterations: int, seed: int = 0) -> MigrationResult:
    new = spec.copy_spec()
    fb = new.feedback_of(node_id)
    if fb is None:
        raise ValueError(f"{node_id} has no feedback")
    fb.iterations = iterations
    out, _ = _assemble(new, sd, seed=seed)
    return MigrationResult(new, out, "approximate", [f"feedback on {node_id}: {iterations} passes"])


def remove_feedback(spec, sd, node_id: str, seed: int = 0) -> MigrationResult:
    new = spec.copy_spec()
    fb = new.feedback_of(node_id)
    if fb is None:
        raise ValueError(f"{node_id} has no feedback")
    new.feedback = [f for f in new.feedback if f.node != node_id]
    new.nodes = [n for n in new.nodes if n.id != fb.via]
    out, _ = _assemble(new, sd, seed=seed)
    return MigrationResult(new, out, "approximate", [f"feedback on {node_id} removed"])


def unshare_weights(spec, sd, node_id: str, seed: int = 0) -> MigrationResult:
    target = spec.node(node_id).share_with
    if target is None:
        raise ValueError(f"{node_id} does not share weights")
    new = spec.copy_spec()
    new.node(node_id).share_with = None
    overrides = {f"blocks.{node_id}." + k[len(f'blocks.{target}.'):]: v
                 for k, v in sd.items() if k.startswith(f"blocks.{target}.")}
    out, _ = _assemble(new, sd, overrides=overrides, seed=seed)
    return MigrationResult(new, out, "exact", [f"{node_id} gets its own copy of {target}'s weights"])


# ---------------------------------------------------------------------------
# connectivity
# ---------------------------------------------------------------------------

def _append_input(new: ArchitectureSpec, sd: dict, dst: str, src: str) -> dict:
    """Add `src` as an extra input of `dst` with zero initial contribution.

    Returns tensor overrides for the merge parameters so the function is unchanged.
    """
    c = new.inputs_of(dst)
    if c is None:
        raise ValueError(f"{dst!r} is not a node with inputs in this graph (nodes: "
                         f"{', '.join(n.id for n in new.nodes)})")
    if src in c.from_:
        raise ValueError(f"{src} already feeds {dst}")
    n_old = len(c.from_)
    overrides = {}
    if c.merge in ("add", "weighted"):
        if c.merge == "weighted":
            old_w = sd[f"merges.{dst}.weights"].float().tolist()
        else:
            old_w = [1.0] * n_old
        c.merge = "weighted"
        c.init_weights = old_w + [0.0]
        overrides[f"merges.{dst}.weights"] = torch.tensor(c.init_weights)
    elif c.merge == "gated":
        alpha = sd[f"merges.{dst}.alpha"]
        overrides[f"merges.{dst}.alpha"] = torch.cat([alpha, torch.zeros(1, dtype=alpha.dtype)])
    elif c.merge == "concat":
        W = sd.get(f"merges.{dst}.proj.weight")
        d = new.stream_dim(dst)
        if W is None:  # single-input concat had no projection
            W = torch.eye(d)
        overrides[f"merges.{dst}.proj.weight"] = torch.cat([W, torch.zeros(d, d, dtype=W.dtype)], 1)
    c.from_.append(src)
    return overrides


def add_skip(spec, sd, src: str, dst: str, seed: int = 0) -> MigrationResult:
    new = spec.copy_spec()
    overrides = _append_input(new, sd, dst, src)
    out, _ = _assemble(new, sd, overrides=overrides, seed=seed)
    return MigrationResult(new, out, "exact", [f"skip connection {src} -> {dst} (zero initial weight)"])


def add_parallel_branch(spec, sd, src: str, dst: str, new_id: str, type_: str = "mlp",
                        hidden_dim: Optional[int] = None, seed: int = 0, **dims) -> MigrationResult:
    """New block fed by `src`, merged into `dst` with zero initial contribution."""
    new = spec.copy_spec()
    hd = hidden_dim or new.stream_dim(src)
    node = _node_from_template(new, new_id, hd, type_, template=src if src != "embedding" else None, **dims)
    _insert_node_after(new, node, src if src != "embedding" else "")
    new.connections.append(ConnectionSpec(**{"from": [src], "to": new_id}))
    overrides = _append_input(new, sd, dst, new_id)
    out, _ = _assemble(new, sd, overrides=overrides, seed=seed)
    return MigrationResult(new, out, "exact",
                           [f"parallel {type_} branch {new_id}: {src} -> {new_id} -> {dst} (zero initial weight)"])


def remove_input(spec, sd, dst: str, src: str, seed: int = 0) -> MigrationResult:
    new = spec.copy_spec()
    c = new.inputs_of(dst)
    if src not in c.from_ or len(c.from_) == 1:
        raise ValueError(f"cannot remove {src} from {dst}")
    i = c.from_.index(src)
    c.from_.pop(i)
    overrides = {}
    if c.merge == "weighted":
        w = sd[f"merges.{dst}.weights"]
        exact = float(w[i]) == 0.0
        keep = [j for j in range(len(w)) if j != i]
        overrides[f"merges.{dst}.weights"] = w[keep]
        c.init_weights = w[keep].float().tolist()
    else:
        exact = False
    out, _ = _assemble(new, sd, overrides=overrides, seed=seed)
    return MigrationResult(new, out, "exact" if exact else "approximate", [f"removed input {src} from {dst}"])


def untie_embeddings(spec, sd, seed: int = 0) -> MigrationResult:
    """FIX 7: give the output layer its own copy of the embedding matrix."""
    if not spec.output.tie_embeddings:
        raise ValueError("embeddings are already untied")
    if spec.stream_dim(spec.output.source) != spec.embedding.dim:
        raise ValueError("untie before changing the output width (out_proj is in the way)")
    new = spec.copy_spec()
    new.output.tie_embeddings = False
    out, _ = _assemble(new, sd, overrides={"lm_head.weight": sd["embed.weight"]}, seed=seed)
    return MigrationResult(new, out, "exact", ["untied input/output embeddings"])
