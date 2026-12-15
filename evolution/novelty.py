"""Architectural novelty: how far a graph has moved from a conventional transformer stack.

Two parts, averaged:

1. Mechanism features: counts of recurrence, adaptive halting, weight sharing, branches,
   learned merges, width boundaries, attention-only / MLP-only blocks, heterogeneous widths.
   Sizes alone ("one more block", "wider MLP") count for little.
2. Graph topology: a Weisfeiler-Lehman (WL) comparison of the labelled computational graphs
   (node = block type, width class, loop membership, sharing; edges = connections with their
   merge type, plus loop back-edges). Two graphs with the same feature counts but different
   wiring get a non-zero distance.

Only ACTIVE structure counts: once a candidate has been trained, mechanisms that do nothing
(a merge weight that stayed ~0, a loop whose extra passes don't change the stream, a block that
contributes nothing to the residual stream) are removed before scoring, so redundant or
computationally inactive structure earns no novelty.

novelty_vs_root     distance from the original Qwen3 graph (0 = identical)
novelty_vs_archive  distance to the nearest other trained candidate (diversity)
"""
from __future__ import annotations

import hashlib
from collections import Counter
from statistics import mean, pstdev
from typing import Optional

from model.architecture_spec import ArchitectureSpec
from model.graph_validator import topo_order

ACTIVE = 0.05   # minimum activity for a mechanism to count

# feature -> (scale at which the feature counts fully, weight)
FEATURES = {
    "loops": (2, 3.0),
    "adaptive_loops": (1, 3.0),
    "extra_loop_passes": (4, 2.0),
    "shared_blocks": (3, 2.5),
    "multi_input_nodes": (3, 2.5),
    "learned_merges": (2, 1.5),
    "projections": (4, 1.5),
    "attention_only": (3, 2.0),
    "mlp_only": (3, 2.0),
    "distinct_hidden": (3, 2.0),
    "mlp_width_cv": (0.3, 1.0),
    "depth_change": (6, 0.5),
    "untied": (1, 0.5),
    "feedback": (1, 3.0),
}


def _active_view(spec: ArchitectureSpec, activity: Optional[dict]) -> tuple[set, set, set]:
    """(inactive extra inputs as (dst, src), inactive loop starts, inactive block ids)."""
    if not activity:
        return set(), set(), set()
    dead_in = {(k.split(":")[1], k.split(":")[2]) for k, v in activity.items()
               if k.startswith("merge:") and v < ACTIVE}
    dead_loop = {k.split(":")[1] for k, v in activity.items() if k.startswith("loop:") and v < ACTIVE / 5}
    dead_blk = {k.split(":")[1] for k, v in activity.items() if k.startswith("block:") and v < ACTIVE / 5}
    # a block whose output reaches the stream only through dead inputs (or dead blocks) is
    # computationally inactive, however large its own contribution measured in isolation
    changed = True
    while changed:
        changed = False
        for n in spec.nodes:
            if n.id in dead_blk or n.id == spec.output.source:
                continue
            outs = [(c.to, n.id) for c in spec.connections if n.id in c.from_]
            if outs and all(e in dead_in or e[0] in dead_blk for e in outs):
                dead_blk.add(n.id)
                changed = True
    return dead_in, dead_loop, dead_blk


def features(spec: ArchitectureSpec, root_blocks: int, activity: Optional[dict] = None) -> dict:
    dead_in, dead_loop, dead_blk = _active_view(spec, activity)
    dead_fb = {k.split(":")[1] for k, v in (activity or {}).items() if k.startswith("feedback:") and v < ACTIVE / 5}
    loops = [r for r in spec.recurrence if r.blocks[0] not in dead_loop]
    mlps = [n.intermediate_dim for n in spec.nodes if n.intermediate_dim]
    live_nodes = [n for n in spec.nodes if n.id not in dead_blk]
    multi = [c for c in spec.connections
             if len([s for s in c.from_[1:] if (c.to, s) not in dead_in]) >= 1]
    proj = sum(1 for c in spec.connections for s in c.from_
               if (c.projection or spec.stream_dim(s) != spec.stream_dim(c.to)) and (c.to, s) not in dead_in)
    return {
        "loops": len(loops),
        "adaptive_loops": sum(1 for r in loops if r.adaptive),
        # Report separately. The topology label distinguishes modes without rescaling old scores.
        "gated_loops": sum(1 for r in loops if r.delta_gate),
        "extra_loop_passes": sum((r.iterations - 1) * len(r.blocks) for r in loops),
        "shared_blocks": sum(1 for n in live_nodes if n.share_with),
        "multi_input_nodes": len(multi),
        "learned_merges": sum(1 for c in multi if c.merge in ("gated", "concat", "weighted")),
        "projections": proj,
        "attention_only": sum(1 for n in live_nodes if n.type == "attention"),
        "mlp_only": sum(1 for n in live_nodes if n.type == "mlp"),
        "distinct_hidden": len({n.hidden_dim for n in live_nodes}) - 1 if live_nodes else 0,
        "mlp_width_cv": (pstdev(mlps) / mean(mlps)) if len(mlps) > 1 else 0.0,
        "depth_change": abs(len(live_nodes) - root_blocks),
        "untied": int(not spec.output.tie_embeddings),
        "feedback": sum(1 for f in spec.feedback if f.node not in dead_fb),
    }


def feature_distance(fa: dict, fb: dict) -> float:
    tot = sum(w for _, w in FEATURES.values())
    return sum(w * min(1.0, abs(fa[k] - fb[k]) / sc) for k, (sc, w) in FEATURES.items()) / tot


def wl_labels(spec: ArchitectureSpec, activity: Optional[dict] = None, rounds: int = 3) -> Counter:
    """Multiset of Weisfeiler-Lehman labels over all rounds (ids never enter the labels)."""
    dead_in, dead_loop, dead_blk = _active_view(spec, activity)
    order = [n for n in topo_order(spec) if n not in dead_blk]   # inactive blocks leave the graph
    loop_of = {}
    for r in spec.recurrence:
        if r.blocks[0] in dead_loop:
            continue
        for b in r.blocks:
            loop_of[b] = f"L{r.iterations}{'g' if r.delta_gate else 'a' if r.adaptive else ''}{'s' if r.share_weights else 'u'}"
    lab = {}
    for nid in order:
        n = spec.node(nid)
        lab[nid] = "|".join([
            "dead" if nid in dead_blk else n.type,
            f"h{n.hidden_dim // 256}", f"m{(n.intermediate_dim or 0) // 512}",
            loop_of.get(nid, "-"), "sh" if n.share_with else "-"])
    lab["embedding"] = "emb"
    ins = {nid: [] for nid in order}
    for c in spec.connections:
        for i, s in enumerate(c.from_):
            if (c.to, s) in dead_in or s in dead_blk or c.to in dead_blk:
                continue
            ins[c.to].append((s, "main" if i == 0 else c.merge))
    for r in spec.recurrence:   # loop back-edge
        if r.blocks[0] not in dead_loop and r.blocks[0] in ins and r.blocks[-1] in ins:
            ins[r.blocks[0]].append((r.blocks[-1], "back"))
    for f in spec.feedback:     # self-feedback edge: g reads the node and feeds back into it
        if f.node in ins and f.via in ins:
            ins[f.node].append((f.via, "feedback"))
            ins[f.via].append((f.node, "feedback_in"))
    for n in spec.nodes:        # sharing edge
        if n.share_with and n.id in ins and n.share_with in ins:
            ins[n.id].append((n.share_with, "share"))
    hist = Counter(lab[n] for n in order)
    cur = dict(lab)
    for _ in range(rounds):
        nxt = {"embedding": "emb"}
        for nid in order:
            neigh = sorted(f"{kind}:{cur[s]}" for s, kind in ins[nid])
            nxt[nid] = hashlib.md5(repr((cur[nid], neigh)).encode()).hexdigest()[:12]
        cur = nxt
        hist.update(cur[n] for n in order)
    return hist


def wl_distance(a: Counter, b: Counter) -> float:
    keys = set(a) | set(b)
    inter = sum(min(a[k], b[k]) for k in keys)
    union = sum(max(a[k], b[k]) for k in keys)
    return 1.0 - inter / union if union else 0.0


def mechanisms(f: dict) -> list[str]:
    names = {"loops": "recurrence", "adaptive_loops": "adaptive halting", "gated_loops": "gated recurrence", "shared_blocks": "weight sharing",
             "multi_input_nodes": "branching/skips", "learned_merges": "learned merges",
             "attention_only": "attention-only blocks", "mlp_only": "MLP-only blocks",
             "distinct_hidden": "heterogeneous widths", "untied": "untied output"}
    return [lab for k, lab in names.items() if f.get(k)]


def score(spec: ArchitectureSpec, root: ArchitectureSpec, others: list[ArchitectureSpec],
          activity: Optional[dict] = None) -> dict:
    rb = len(root.nodes)
    f, fr = features(spec, rb, activity), features(root, rb)
    wl, wl_root = wl_labels(spec, activity), wl_labels(root)
    feat_d, topo_d = feature_distance(f, fr), wl_distance(wl, wl_root)
    vs_root = 0.5 * feat_d + 0.5 * topo_d
    vs_archive = 1.0
    for o in others:
        d = 0.5 * feature_distance(f, features(o, rb)) + 0.5 * wl_distance(wl, wl_labels(o))
        vs_archive = min(vs_archive, d)
    return {"novelty_vs_root": round(vs_root, 4), "novelty_vs_archive": round(vs_archive, 4),
            "feature_distance": round(feat_d, 4), "topology_distance": round(topo_d, 4),
            "activity_aware": activity is not None, "mechanisms": mechanisms(f),
            "features": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in f.items()}}
