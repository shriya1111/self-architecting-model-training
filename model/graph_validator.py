"""Static validation and cost estimation of architecture specs (T0, CPU, free)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .architecture_spec import ArchitectureSpec, NodeSpec


class SpecError(ValueError):
    pass


@dataclass
class ResourceLimits:
    max_params: Optional[int] = None
    max_flops_per_token: Optional[float] = None
    max_iterations: int = 4
    dim_multiple: int = 64  # "hardware-compatible" widths
    max_nodes: int = 64
    seq_len: int = 2048  # used for attention FLOPs estimate


@dataclass
class Estimate:
    params: int
    flops_per_token_fwd: float
    effective_depth: int
    block_executions: int
    details: dict = field(default_factory=dict)

    @property
    def flops_per_token_train(self) -> float:
        return 3.0 * self.flops_per_token_fwd


# ---------------------------------------------------------------------------
# parameter counting
# ---------------------------------------------------------------------------

def node_params(n: NodeSpec) -> int:
    p = 0
    d = n.hidden_dim
    if n.has_attention:
        hq, hk, hd = n.num_heads, n.num_kv_heads, n.head_dim
        p += d * hq * hd + 2 * d * hk * hd + hq * hd * d  # q,k,v,o
        p += 2 * hd + d  # q_norm, k_norm, input norm
    if n.has_mlp:
        p += 3 * d * n.intermediate_dim + d  # gate, up, down, norm
    return p


def node_matmul_flops(n: NodeSpec, seq_len: int) -> float:
    """Forward FLOPs per token for one execution of the block."""
    f = 0.0
    d = n.hidden_dim
    if n.has_attention:
        hq, hk, hd = n.num_heads, n.num_kv_heads, n.head_dim
        f += 2 * (d * hq * hd + 2 * d * hk * hd + hq * hd * d)
        # QK^T and AV with causal mask: average context seq_len / 2
        f += 2 * 2 * hq * hd * (seq_len / 2)
    if n.has_mlp:
        f += 2 * 3 * d * n.intermediate_dim
    return f


def _edge_projection_params(spec: ArchitectureSpec) -> tuple[int, float]:
    p, f = 0, 0.0
    for c in spec.connections:
        dst = spec.stream_dim(c.to)
        for src in c.from_:
            sd = spec.stream_dim(src)
            if sd != dst or c.projection:
                p += sd * dst
                f += 2 * sd * dst
        if c.merge == "concat" and len(c.from_) > 1:
            p += len(c.from_) * dst * dst
            f += 2 * len(c.from_) * dst * dst
        if c.merge == "gated":
            p += (len(c.from_) - 1) * (dst * dst + dst + 1)
            f += 2 * (len(c.from_) - 1) * dst * dst
        if c.merge == "weighted":
            p += len(c.from_)
    src_dim = spec.stream_dim(spec.output.source)
    if src_dim != spec.embedding.dim and spec.output.tie_embeddings:
        p += src_dim * spec.embedding.dim
        f += 2 * src_dim * spec.embedding.dim
    return p, f


def estimate(spec: ArchitectureSpec, seq_len: int = 2048) -> Estimate:
    V, E = spec.embedding.vocab_size, spec.embedding.dim
    params = V * E  # embedding
    out_dim = E if spec.output.tie_embeddings else spec.stream_dim(spec.output.source)
    if not spec.output.tie_embeddings:
        params += V * out_dim
    params += out_dim  # final norm
    flops = 2.0 * V * out_dim  # lm head

    details = {}
    executions = 0
    via_of = {f.via: f for f in spec.feedback}
    for n in spec.nodes:
        loop = spec.loop_of(n.id)
        reps = loop.iterations if loop else 1
        fb = spec.feedback_of(n.id)
        if fb:                       # the block runs once per feedback pass
            reps *= fb.iterations
        if n.id in via_of:           # g runs between passes, on every pass of its target's loop
            f = via_of[n.id]
            tl = spec.loop_of(f.node)
            reps = (tl.iterations if tl else 1) * (f.iterations - 1)
        own = node_params(n) if n.share_with is None else 0
        if loop and not loop.share_weights:
            own *= loop.iterations
        params += own
        flops += reps * node_matmul_flops(n, seq_len)
        executions += reps
        details[n.id] = {"params": own, "executions": reps}
    for r in spec.recurrence:
        if r.reinject_input:
            params += 1
        if r.delta_gate:
            d = spec.node(r.blocks[0]).hidden_dim
            params += d
            flops += 3 * d
        if r.adaptive:   # halting unit: Linear(d, 1), evaluated after every pass
            d = spec.node(r.blocks[-1]).hidden_dim
            params += d + 1
            flops += 2 * d * r.iterations
    ep, ef = _edge_projection_params(spec)
    params += ep
    flops += ef
    depth = _effective_depth(spec)
    return Estimate(params=int(params), flops_per_token_fwd=flops, effective_depth=depth,
                    block_executions=executions, details=details)


def _effective_depth(spec: ArchitectureSpec) -> int:
    """Longest path (in block executions) from the embedding to the output."""
    order = topo_order(spec)
    depth = {"embedding": 0}
    vias = spec.feedback_vias()
    for nid in order:
        if nid in vias:
            continue
        c = spec.inputs_of(nid)
        loop = spec.loop_of(nid)
        reps = loop.iterations if loop else 1
        fb = spec.feedback_of(nid)
        if fb:   # each pass is block, then g: 2K-1 sequential executions per loop pass
            reps *= 2 * fb.iterations - 1
        depth[nid] = max(depth[s] for s in c.from_) + reps
    return depth[spec.output.source]


# ---------------------------------------------------------------------------
# structure
# ---------------------------------------------------------------------------

def topo_order(spec: ArchitectureSpec) -> list[str]:
    """Kahn's algorithm, stable with respect to declaration order."""
    ids = spec.node_ids()
    pos = {nid: i for i, nid in enumerate(ids)}
    remaining = {i: 0 for i in ids}
    succ: dict[str, list[str]] = {}
    for c in spec.connections:
        for s in c.from_:
            succ.setdefault(s, []).append(c.to)
            if s != "embedding":
                remaining[c.to] += 1
    pending = sorted([i for i in ids if remaining[i] == 0], key=pos.get)
    order: list[str] = []
    while pending:
        nid = pending.pop(0)
        order.append(nid)
        for t in succ.get(nid, []):
            remaining[t] -= 1
            if remaining[t] == 0:
                pending.append(t)
                pending.sort(key=pos.get)
    if len(order) != len(ids):
        raise SpecError("connection graph contains a cycle (use `recurrence` for loops)")
    return order


def validate(spec: ArchitectureSpec, limits: Optional[ResourceLimits] = None) -> Estimate:
    """Raise SpecError if the spec is invalid; return the cost estimate otherwise."""
    limits = limits or ResourceLimits()
    ids = spec.node_ids()
    if len(set(ids)) != len(ids):
        raise SpecError("duplicate node ids")
    if "embedding" in ids:
        raise SpecError("'embedding' is reserved")
    if len(ids) == 0:
        raise SpecError("architecture has no nodes")
    if len(ids) > limits.max_nodes:
        raise SpecError(f"too many nodes ({len(ids)} > {limits.max_nodes})")
    known = set(ids) | {"embedding"}

    # per-node checks
    for n in spec.nodes:
        if n.hidden_dim % limits.dim_multiple:
            raise SpecError(f"{n.id}: hidden_dim {n.hidden_dim} not a multiple of {limits.dim_multiple}")
        if n.has_attention:
            if not n.num_heads or not n.num_kv_heads:
                raise SpecError(f"{n.id}: attention block needs num_heads and num_kv_heads")
            if n.num_heads % n.num_kv_heads:
                raise SpecError(f"{n.id}: num_heads must be a multiple of num_kv_heads")
            if n.head_dim % 2:
                raise SpecError(f"{n.id}: head_dim must be even for RoPE")
        if n.has_mlp:
            if not n.intermediate_dim:
                raise SpecError(f"{n.id}: MLP block needs intermediate_dim")
            if n.intermediate_dim % limits.dim_multiple:
                raise SpecError(f"{n.id}: intermediate_dim not a multiple of {limits.dim_multiple}")
        if n.share_with is not None:
            if n.share_with == n.id or n.share_with not in ids:
                raise SpecError(f"{n.id}: invalid share_with target {n.share_with!r}")
            tgt = spec.node(n.share_with)
            if tgt.share_with is not None:
                raise SpecError(f"{n.id}: share_with target must own its weights")
            same = n.model_dump(exclude={"id", "share_with"}) == tgt.model_dump(exclude={"id", "share_with"})
            if not same:
                raise SpecError(f"{n.id}: share_with target {tgt.id} has a different shape")

    # connections: exactly one incoming spec per node, known sources
    incoming = {}
    for c in spec.connections:
        if c.to not in ids:
            raise SpecError(f"connection to unknown node {c.to!r}")
        if c.to in incoming:
            raise SpecError(f"node {c.to} has more than one incoming connection spec (list all sources in one)")
        incoming[c.to] = c
        for s in c.from_:
            if s not in known:
                raise SpecError(f"connection from unknown node {s!r}")
            if s == c.to:
                raise SpecError(f"self-connection on {s}")
        if len(set(c.from_)) != len(c.from_):
            raise SpecError(f"duplicate sources into {c.to}")
        if c.merge == "weighted" and c.init_weights is not None and len(c.init_weights) != len(c.from_):
            raise SpecError(f"init_weights length mismatch for {c.to}")
        if c.merge in ("gated",) and len(c.from_) < 2:
            raise SpecError(f"gated merge into {c.to} needs at least two inputs")
    vias = spec.feedback_vias()
    for nid in ids:
        if nid not in incoming and nid not in vias:
            raise SpecError(f"node {nid} has no input")
    fb_nodes = set()
    for f in spec.feedback:
        if f.node not in ids or f.via not in ids:
            raise SpecError(f"feedback references unknown node ({f.node} via {f.via})")
        if f.node == f.via:
            raise SpecError("feedback via must be a separate block")
        if f.node in fb_nodes:
            raise SpecError(f"{f.node} has more than one feedback")
        if f.node in vias:
            raise SpecError(f"{f.node} is itself a feedback block")
        fb_nodes.add(f.node)
        if spec.node(f.via).hidden_dim != spec.node(f.node).hidden_dim:
            raise SpecError(f"feedback block {f.via} must have {f.node}'s width {spec.node(f.node).hidden_dim}")
        if f.via in incoming or any(f.via in c.from_ for c in spec.connections) or f.via == spec.output.source:
            raise SpecError(f"feedback block {f.via} must not have graph connections")
        if any(f.via in r.blocks for r in spec.recurrence):
            raise SpecError(f"feedback block {f.via} cannot be in a loop (its target {f.node} may be)")
        if f.iterations > limits.max_iterations:
            raise SpecError(f"feedback on {f.node} has {f.iterations} passes > limit {limits.max_iterations}")
    if len(vias) != len(spec.feedback):
        raise SpecError("each feedback needs its own block")

    order = topo_order(spec)  # raises on cycles

    # reachability: every node must feed the output (no dead compute)
    if spec.output.source not in ids:
        raise SpecError("output.source must be a node")
    live = {spec.output.source}
    for nid in reversed(order):
        if nid in live:
            for s in incoming[nid].from_:
                live.add(s)
    dead = [i for i in ids if i not in live and i not in vias]
    if dead:
        raise SpecError(f"nodes do not contribute to the output: {dead}")

    # recurrence
    in_loop: dict[str, int] = {}
    for li, r in enumerate(spec.recurrence):
        if r.delta_gate and (len(r.blocks) != 1 or r.iterations != 2 or r.adaptive
                             or r.reinject_input or not r.share_weights):
            raise SpecError("delta_gate requires one shared block, two fixed passes, no reinjection")
        if r.iterations > limits.max_iterations:
            raise SpecError(f"loop {r.blocks} has {r.iterations} iterations > limit {limits.max_iterations}")
        for b in r.blocks:
            if b not in ids:
                raise SpecError(f"loop references unknown node {b}")
            if b in in_loop:
                raise SpecError(f"node {b} is in more than one loop")
            in_loop[b] = li
        start = order.index(r.blocks[0])
        for prev, cur in zip(r.blocks, r.blocks[1:]):
            c = incoming[cur]
            if c.from_[0] != prev:
                raise SpecError(f"loop chain broken: {cur} must take {prev} as its main input")
            # side inputs into a looped block are allowed when they are computed before the loop
            # starts (the same value is merged in on every pass)
            for side in c.from_[1:]:
                if side in r.blocks or (side != "embedding" and order.index(side) > start):
                    raise SpecError(f"loop chain broken: side input {side} of {cur} must be computed before "
                                    f"the loop starts (side inputs from inside the loop are not supported)")
        first, last = spec.node(r.blocks[0]), spec.node(r.blocks[-1])
        if first.hidden_dim != last.hidden_dim:
            raise SpecError("loop start and end must have the same hidden_dim")
        # loop must occupy a contiguous run of the execution order
        pos = sorted(order.index(b) for b in r.blocks)
        if pos != list(range(pos[0], pos[0] + len(pos))):
            raise SpecError(f"loop {r.blocks} is not contiguous in execution order")
        if [order[p] for p in pos] != r.blocks:
            raise SpecError(f"loop {r.blocks} is not in execution order")
        # interior blocks must not be consumed from outside the loop
        for b in r.blocks[:-1]:
            for c in spec.consumers_of(b):
                if c.to not in r.blocks:
                    raise SpecError(f"{b} is inside a loop; only the last loop block may feed nodes outside it")
        if not r.share_weights:
            for b in r.blocks:
                if spec.node(b).share_with:
                    raise SpecError("unshared loops cannot contain share_with nodes")

    est = estimate(spec, seq_len=limits.seq_len)
    if limits.max_params is not None and est.params > limits.max_params:
        raise SpecError(f"parameter count {est.params:,} exceeds limit {limits.max_params:,}")
    if limits.max_flops_per_token is not None and est.flops_per_token_fwd > limits.max_flops_per_token:
        raise SpecError(
            f"forward FLOPs/token {est.flops_per_token_fwd:.3e} exceeds limit {limits.max_flops_per_token:.3e}")
    return est
