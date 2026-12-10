"""Append-only experiment archive.

Every write appends a full snapshot of one candidate to a JSONL file, chained
by SHA-256 so later tampering is detectable (`verify()`). The architect never
receives a handle to this object; it only sees read-only summaries.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

Status = Literal["proposed", "rejected_t0", "training", "trained", "promoted", "rejected",
                 "failed", "selected", "control", "root"]
POINTS = ("A", "B", "C")


class PointMetrics(BaseModel):
    """Measurement at one of the three checkpoints for one model."""
    val_loss: Optional[float] = None
    retention: Optional[float] = None          # e.g. general-domain loss delta vs the root (lower = better)
    benchmarks: dict[str, float] = Field(default_factory=dict)
    tokens: int = 0                            # training tokens since the parent checkpoint
    flops: float = 0.0
    cost: float = 0.0
    run_id: Optional[str] = None
    source: Literal["measured", "mock"] = "measured"


class PointPair(BaseModel):
    """Candidate vs unchanged control at one checkpoint (A: after modification,
    B: after intermediate healing, C: after extended training / consolidation)."""
    candidate: Optional[PointMetrics] = None
    control: Optional[PointMetrics] = None
    control_id: Optional[str] = None
    status: Literal["measured", "not_reached"] = "not_reached"
    reason: Optional[str] = None

    @property
    def gap(self) -> Optional[float]:
        if self.candidate and self.control and self.candidate.val_loss is not None \
                and self.control.val_loss is not None:
            return self.candidate.val_loss - self.control.val_loss
        return None


class Candidate(BaseModel):
    id: str
    parent_ids: list[str] = Field(default_factory=list)
    branch: Optional[str] = None
    generation: int = 0
    spec: dict
    fingerprint: str
    checkpoint: Optional[str] = None
    optimizer_state: Optional[str] = None
    modifications: list[dict] = Field(default_factory=list)
    proposal: Optional[dict] = None              # architect proposal incl. predictions
    migration_label: Optional[str] = None
    migration_notes: list[str] = Field(default_factory=list)
    training_history: list[dict] = Field(default_factory=list)
    evaluations: dict[str, Any] = Field(default_factory=dict)  # tier -> metrics
    points: dict[str, PointPair] = Field(default_factory=lambda: {p: PointPair() for p in POINTS})
    tokens_trained: int = 0                      # this candidate's own training tokens
    flops_trained: float = 0.0
    cost: float = 0.0                            # dollars spent on this candidate (incl. evals)
    inference_flops_per_token: Optional[float] = None
    params: Optional[int] = None
    status: Status = "proposed"
    status_reason: Optional[str] = None
    tier: str = "T0"
    created: float = Field(default_factory=time.time)


class Archive:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._cands: dict[str, Candidate] = {}
        self._order: list[str] = []
        self._last_hash = "0" * 64
        if self.path.exists():
            self._load()

    def _load(self):
        for line in self.path.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            c = Candidate.model_validate(rec["candidate"])
            if c.id not in self._cands:
                self._order.append(c.id)
            self._cands[c.id] = c
            self._last_hash = rec["hash"]

    def put(self, cand: Candidate, event: str = "update") -> Candidate:
        payload = cand.model_dump(mode="json")
        body = json.dumps({"event": event, "ts": time.time(), "candidate": payload}, sort_keys=True)
        h = hashlib.sha256((self._last_hash + body).encode()).hexdigest()
        rec = json.loads(body)
        rec["prev"] = self._last_hash
        rec["hash"] = h
        with self.path.open("a") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
        self._last_hash = h
        if cand.id not in self._cands:
            self._order.append(cand.id)
        self._cands[cand.id] = Candidate.model_validate(payload)
        return self._cands[cand.id]

    def verify(self) -> bool:
        prev = "0" * 64
        for line in self.path.read_text().splitlines():
            rec = json.loads(line)
            body = json.dumps({k: rec[k] for k in ("event", "ts", "candidate")}, sort_keys=True)
            if rec["prev"] != prev or hashlib.sha256((prev + body).encode()).hexdigest() != rec["hash"]:
                return False
            prev = rec["hash"]
        return True

    def get(self, cid: str) -> Candidate:
        return self._cands[cid]

    def __contains__(self, cid):
        return cid in self._cands

    def all(self) -> list[Candidate]:
        return [self._cands[i] for i in self._order]

    def children(self, cid: str) -> list[Candidate]:
        return [c for c in self.all() if cid in c.parent_ids]

    def next_id(self, prefix: str = "cand") -> str:
        n = sum(1 for i in self._order if i.startswith(prefix))
        return f"{prefix}_{n:03d}"

    def intervention_records(self) -> list[dict]:
        """Section 11/20: the architecture intervention dataset (successes AND failures)."""
        out = []
        for c in self.all():
            if not c.parent_ids or c.status in ("control", "root"):
                continue
            out.append({
                "candidate": c.id, "parent_architecture": c.parent_ids, "branch": c.branch,
                "proposed_change": c.modifications, "architect_prediction": (c.proposal or {}).get("expected_benefit"),
                "weight_migration": c.migration_label,
                "points": {p: {"candidate": pp.candidate.val_loss if pp.candidate else None,
                               "control": pp.control.val_loss if pp.control else None,
                               "status": pp.status} for p, pp in c.points.items()},
                "tokens": c.tokens_trained, "flops": c.flops_trained, "cost": c.cost,
                "inference_flops_per_token": c.inference_flops_per_token,
                "status": c.status, "reason": c.status_reason,
            })
        return out
