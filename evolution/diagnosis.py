"""Why did a candidate fail (or succeed)? Feedback for the architect and the reports.

Separates four very different reasons a structural change can look bad:

  invalid_spec / not_novel / resource_limit
      the proposal never reached training (free pre-check)
  transplant_damage
      the weight migration itself hurt: the candidate starts well behind its control at
      point A (before any training). If it then closes most of that gap, the damage was
      from transplanting weights, not from the architecture.
  healing_incomplete
      still catching up when the budget for this candidate ran out (gap shrinking fast)
  no_effect
      exact migration, and the new structure made no measurable difference in this many
      tokens (new capacity not used yet) - not evidence that the architecture is worse
  architecture_worse
      started level (or recovered) and then fell behind, or stopped improving relative to
      the control: the structure itself appears worse at this scale
  improved / efficiency
      beat the control beyond noise, or matched it with less compute
"""
from __future__ import annotations

from typing import Optional

from .archive import Candidate


def diagnose(c: Candidate, thr: float) -> dict:
    st, reason = c.status, (c.status_reason or "")
    if st == "rejected_t0":
        if reason.startswith("not novel"):
            return {"category": "not_novel", "stage": "pre-check", "explanation": reason}
        if "exceeds" in reason or "limit" in reason:
            return {"category": "resource_limit", "stage": "pre-check", "explanation": reason}
        return {"category": "invalid_spec", "stage": "pre-check", "explanation": reason}
    if st == "failed":
        return {"category": "training_failure", "stage": "training", "explanation": reason}
    gA, gB, gC = c.points["A"].gap, c.points["B"].gap, c.points["C"].gap
    if gA is None or gB is None:
        return {"category": "pending", "stage": "training", "explanation": "not measured yet"}
    last = gC if gC is not None else gB
    big_start = gA > 5 * thr
    recovery = None if gA <= 0 else (gA - last) / gA
    out = {"gap_A": gA, "gap_B": gB, "gap_C": gC, "recovery_fraction": recovery}
    if st in ("promoted", "selected"):
        kind = c.evaluations.get("win_type", "loss")
        val = c.evaluations.get("validated")
        out.update(category="efficiency" if kind == "efficiency" else "improved", stage="decision",
                   explanation=("validated across seeds" if val else "not validated across seeds") +
                   (f"; {c.evaluations.get('efficiency_check', '')}" if kind == "efficiency" else ""))
        return out
    if big_start:
        recent = None
        if gC is not None and gB > 0:
            recent = (gB - gC) / gB          # fraction of the remaining gap closed during T2
        if last <= thr:
            out.update(category="transplant_damage", stage="weight migration",
                       explanation=f"weight transplant cost {gA:+.4f} at A but healing closed it "
                                   f"({last:+.4f}); the architecture itself is not worse at this scale")
        elif (recent is not None and recent >= 0.3) or (gC is None and recovery is not None and recovery >= 0.5):
            out.update(category="healing_incomplete", stage="healing",
                       explanation=f"weight transplant cost {gA:+.4f}; {100 * (recovery or 0):.0f}% recovered and "
                                   f"still closing ({last:+.4f} at the last point) - inconclusive, needs longer healing")
        else:
            out.update(category="architecture_worse", stage="architecture",
                       explanation=f"started {gA:+.4f} behind and stopped catching up ({last:+.4f}): "
                                   f"the structure (or its transplant) is not recovering")
        return out
    if abs(last) <= thr:
        out.update(category="no_effect", stage="architecture",
                   explanation=f"started level ({gA:+.4f}) and stayed level ({last:+.4f}): the new structure "
                               f"was not used enough to matter in this many tokens")
    elif last > thr:
        out.update(category="architecture_worse", stage="architecture",
                   explanation=f"started level ({gA:+.4f}) but fell behind ({last:+.4f})")
    else:
        out.update(category="improved_not_confirmed", stage="decision",
                   explanation=f"ahead at the last point ({last:+.4f}) but not confirmed")
    return out


CATEGORY_OF_OP = {
    "set_mlp_width": "width", "redistribute_mlp": "width", "set_hidden_dim": "heterogeneous width",
    "insert_block": "depth", "remove_block": "depth", "duplicate_block": "depth", "swap_blocks": "depth",
    "add_loop": "recurrence", "set_loop_iterations": "recurrence", "remove_loop": "recurrence",
    "make_loop_adaptive": "dynamic computation",
    "share_weights": "weight sharing", "unshare_weights": "weight sharing",
    "add_skip": "connectivity", "remove_input": "connectivity", "add_parallel_branch": "branching",
    "untie_embeddings": "other", "new_graph": "new graph", "crossover": "crossover",
}


def categories(c: Candidate) -> set[str]:
    return {CATEGORY_OF_OP.get(m.get("op"), "other") for m in c.modifications} or {"other"}


def exploration_summary(cands: list[Candidate]) -> dict:
    """How often each kind of structural change was tried and what happened to it."""
    out: dict = {}
    for c in cands:
        if not c.parent_ids or c.status == "control":
            continue
        for cat in categories(c):
            d = out.setdefault(cat, {"tried": 0, "reached_training": 0, "promoted": 0})
            d["tried"] += 1
            d["reached_training"] += int(c.status not in ("rejected_t0", "proposed"))
            d["promoted"] += int(c.status in ("promoted", "selected"))
    return out


def lesson_line(c: Candidate, thr: float) -> Optional[str]:
    if not c.parent_ids or c.status in ("control", "training", "proposed", "trained"):
        return None
    d = c.evaluations.get("diagnosis") or diagnose(c, thr)
    ops = ", ".join(m.get("op", "?") for m in c.modifications)
    h = c.evaluations.get("hypothesis") or {}
    tail = f" | hypothesis {h['reasoning_supported']}: {h.get('summary', '')}" if h.get("reasoning_supported") else ""
    line = f"{c.id} [{ops}] -> {d['category']} ({d.get('stage')}): {d['explanation']}{tail}"
    return line if len(line) <= 500 else line[:500] + "..."   # error texts can embed whole specs
