"""Architectural novelty: how far a graph has moved from a conventional transformer stack.

A feature vector of structural mechanisms (not of hyperparameter values alone), so that
"one more block" or "wider MLP" counts for little, while recurrence, sharing, branching,
heterogeneous widths, attention-only / MLP-only blocks and multi-input merges count for a lot.

novelty_vs_root     how different from the original Qwen3 graph (0 = identical)
novelty_vs_archive  distance to the nearest other trained candidate (diversity)
"""
from __future__ import annotations

from statistics import mean, pstdev

from model.architecture_spec import ArchitectureSpec

# feature -> (scale at which the feature counts fully, weight)
FEATURES = {
    "loops": (2, 3.0),                 # number of recurrent regions
    "extra_loop_passes": (4, 2.0),     # sum of (iterations - 1) x blocks in loops
    "shared_blocks": (3, 2.5),         # blocks reusing another block's weights
    "multi_input_nodes": (3, 2.5),     # branches / skips (nodes with several inputs)
    "learned_merges": (2, 1.5),        # gated / concat / weighted merges
    "projections": (4, 1.5),           # residual-width boundaries
    "attention_only": (3, 2.0),
    "mlp_only": (3, 2.0),
    "distinct_hidden": (3, 2.0),       # heterogeneous residual widths
    "mlp_width_cv": (0.3, 1.0),        # spread of MLP widths across blocks
    "depth_change": (6, 0.5),          # |blocks - original blocks|
    "untied": (1, 0.5),
}


def features(spec: ArchitectureSpec, root_blocks: int) -> dict:
    mlps = [n.intermediate_dim for n in spec.nodes if n.intermediate_dim]
    multi = [c for c in spec.connections if len(c.from_) > 1]
    proj = sum(1 for c in spec.connections for s in c.from_
               if c.projection or spec.stream_dim(s) != spec.stream_dim(c.to))
    return {
        "loops": len(spec.recurrence),
        "extra_loop_passes": sum((r.iterations - 1) * len(r.blocks) for r in spec.recurrence),
        "shared_blocks": sum(1 for n in spec.nodes if n.share_with),
        "multi_input_nodes": len(multi),
        "learned_merges": sum(1 for c in multi if c.merge in ("gated", "concat", "weighted")),
        "projections": proj,
        "attention_only": sum(1 for n in spec.nodes if n.type == "attention"),
        "mlp_only": sum(1 for n in spec.nodes if n.type == "mlp"),
        "distinct_hidden": len({n.hidden_dim for n in spec.nodes}) - 1,
        "mlp_width_cv": (pstdev(mlps) / mean(mlps)) if len(mlps) > 1 else 0.0,
        "depth_change": abs(len(spec.nodes) - root_blocks),
        "untied": int(not spec.output.tie_embeddings),
    }


def distance(fa: dict, fb: dict) -> float:
    """Weighted, saturating L1 distance in [0, 1]."""
    tot = sum(w for _, w in FEATURES.values())
    d = sum(w * min(1.0, abs(fa[k] - fb[k]) / sc) for k, (sc, w) in FEATURES.items())
    return d / tot


def mechanisms(f: dict) -> list[str]:
    names = {"loops": "recurrence", "shared_blocks": "weight sharing", "multi_input_nodes": "branching/skips",
             "learned_merges": "learned merges", "attention_only": "attention-only blocks",
             "mlp_only": "MLP-only blocks", "distinct_hidden": "heterogeneous widths", "untied": "untied output"}
    return [lab for k, lab in names.items() if f.get(k)]


def score(spec: ArchitectureSpec, root: ArchitectureSpec, others: list[ArchitectureSpec]) -> dict:
    rb = len(root.nodes)
    f = features(spec, rb)
    fr = features(root, rb)
    vs_root = distance(f, fr)
    vs_archive = min((distance(f, features(o, rb)) for o in others), default=1.0)
    return {"novelty_vs_root": round(vs_root, 4), "novelty_vs_archive": round(vs_archive, 4),
            "mechanisms": mechanisms(f), "features": {k: (round(v, 4) if isinstance(v, float) else v)
                                                      for k, v in f.items()}}
