"""Simple, deterministic parent selection (no evolutionary framework).

score = w_perf * performance + w_eff * efficiency + w_ret * retention
      + w_div * diversity + w_traj * trajectory     (each roughly z-scored)
p(parent) ∝ exp(score / temperature) / (1 + n_children) * status_factor

performance  - (candidate - control) validation-loss gap at its latest point
efficiency   - inference FLOPs relative to the root
retention    - retention penalty
diversity    mean structural distance to other trained candidates
trajectory   how much the gap improved from point A to the latest point
Rejected candidates stay selectable at a reduced weight so ideas can be revisited.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from statistics import mean, pstdev
from typing import Optional

from model.architecture_spec import ArchitectureSpec
from .archive import Archive, Candidate
from .lineage import structural_distance

STATUS_FACTOR = {"root": 1.0, "trained": 1.0, "promoted": 1.2, "selected": 1.2, "rejected": 0.3}


@dataclass
class SelectionWeights:
    performance: float = 1.0
    efficiency: float = 0.3
    retention: float = 0.5
    diversity: float = 0.3
    trajectory: float = 0.3
    novelty: float = 0.3
    temperature: float = 1.0


@dataclass
class ScoredParent:
    id: str
    score: float
    prob: float
    parts: dict = field(default_factory=dict)


def _latest_gap(c: Candidate) -> Optional[float]:
    for p in ("C", "B", "A"):
        g = c.points[p].gap
        if g is not None:
            return g
    return None


def _trajectory(c: Candidate) -> Optional[float]:
    ga = c.points["A"].gap
    gl = _latest_gap(c)
    if ga is None or gl is None:
        return None
    return ga - gl  # positive = closing the gap / pulling ahead


def _z(values: dict[str, Optional[float]]) -> dict[str, float]:
    xs = [v for v in values.values() if v is not None]
    if not xs:
        return {k: 0.0 for k in values}
    mu, sd = mean(xs), pstdev(xs) or 1.0
    return {k: 0.0 if v is None else (v - mu) / sd for k, v in values.items()}


def score_parents(archive: Archive, active_branches: Optional[list[str]] = None,
                  root_flops: Optional[float] = None, w: SelectionWeights = SelectionWeights()) -> list[ScoredParent]:
    pool = [c for c in archive.all() if c.status in STATUS_FACTOR and c.checkpoint
            and (active_branches is None or c.branch in active_branches)]
    if not pool:
        return []
    specs = {c.id: ArchitectureSpec.from_dict(c.spec) for c in pool}
    perf = _z({c.id: (None if _latest_gap(c) is None else -_latest_gap(c)) for c in pool})
    eff = _z({c.id: (None if not (c.inference_flops_per_token and root_flops)
                     else -c.inference_flops_per_token / root_flops) for c in pool})
    ret = _z({c.id: None if c.points["B"].candidate is None or c.points["B"].candidate.retention is None
              else -c.points["B"].candidate.retention for c in pool})
    div = _z({c.id: (mean(structural_distance(specs[c.id], specs[o.id]) for o in pool if o.id != c.id)
                     if len(pool) > 1 else None) for c in pool})
    traj = _z({c.id: _trajectory(c) for c in pool})
    nov = _z({c.id: (c.evaluations.get("novelty") or {}).get("novelty_vs_root") for c in pool})
    out = []
    for c in pool:
        parts = {"performance": perf[c.id], "efficiency": eff[c.id], "retention": ret[c.id],
                 "diversity": div[c.id], "trajectory": traj[c.id], "novelty": nov[c.id]}
        s = sum(getattr(w, k) * v for k, v in parts.items())
        factor = STATUS_FACTOR[c.status]
        if c.evaluations.get("role") == "exploratory_parent":
            factor = 1.0   # unconventional and still viable: a full-weight parent, not a discarded one
        weight = math.exp(s / w.temperature) / (1 + len(archive.children(c.id))) * factor
        out.append(ScoredParent(c.id, s, weight, parts))
    total = sum(p.prob for p in out)
    for p in out:
        p.prob /= total
    return sorted(out, key=lambda p: -p.prob)


def select_parent(archive: Archive, rng: random.Random, **kw) -> Optional[ScoredParent]:
    scored = score_parents(archive, **kw)
    if not scored:
        return None
    r, acc = rng.random(), 0.0
    for p in scored:
        acc += p.prob
        if r <= acc:
            return p
    return scored[-1]
