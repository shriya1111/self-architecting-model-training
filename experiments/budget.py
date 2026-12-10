"""Centralised, concurrency-safe budget ledger shared by every branch and job.

* Every job reserves its estimated MAXIMUM cost atomically before it starts
  (SQLite `BEGIN IMMEDIATE`), so concurrent branches cannot overspend a pot.
* Protected pots (consolidation, baseline, final evaluation) cannot be used
  before the project reaches the phase that unlocks them, and their money can
  never be moved into exploration.
* A job's maximum runtime is derived from its reservation; jobs are settled
  with their actual cost and a per-category breakdown.
"""
from __future__ import annotations

import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

PHASES = ["setup", "calibration", "exploration", "confirmation", "frozen", "consolidated", "final"]
CATEGORIES = ["gpu", "cpu", "memory", "storage", "api", "teacher", "evaluation", "checkpoint", "failed", "other"]

# The doc's allocation (section 14). unlock = first phase in which the pot may be spent.
DEFAULT_POTS = {
    "calibration":   {"amount": 5.0,  "protected": False, "unlock": "calibration"},
    "exploration":   {"amount": 35.0, "protected": False, "unlock": "exploration"},
    "confirmation":  {"amount": 15.0, "protected": False, "unlock": "confirmation"},
    "consolidation": {"amount": 35.0, "protected": True,  "unlock": "frozen"},
    "baseline":      {"amount": 35.0, "protected": True,  "unlock": "frozen"},
    "final_eval":    {"amount": 8.0,  "protected": True,  "unlock": "consolidated"},
    "architect_api": {"amount": 4.0,  "protected": False, "unlock": "setup"},
    "storage":       {"amount": 3.0,  "protected": False, "unlock": "setup"},
    "reserve":       {"amount": 10.0, "protected": False, "unlock": "setup"},
}
TOTAL_BUDGET = 150.0


class BudgetError(RuntimeError):
    pass


@dataclass
class Reservation:
    id: str
    pot: str
    job: str
    max_cost: float
    max_runtime_s: Optional[float]


class Ledger:
    def __init__(self, path: str | Path, total: float = TOTAL_BUDGET):
        self.path = str(path)
        self.total = total
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript("""
            CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE IF NOT EXISTS pots (name TEXT PRIMARY KEY, amount REAL, protected INTEGER, unlock TEXT);
            CREATE TABLE IF NOT EXISTS reservations (
                id TEXT PRIMARY KEY, pot TEXT, job TEXT, max_cost REAL, status TEXT,
                actual REAL, breakdown TEXT, created REAL, settled REAL, note TEXT);
            CREATE TABLE IF NOT EXISTS transfers (ts REAL, src TEXT, dst TEXT, amount REAL, reason TEXT);
            CREATE TABLE IF NOT EXISTS adjustments (
                ts REAL, reservation TEXT, old_actual REAL, new_actual REAL, reason TEXT);
            """)

    @contextmanager
    def _conn(self):
        c = sqlite3.connect(self.path, timeout=60, isolation_level=None)
        try:
            yield c
        finally:
            c.close()

    @contextmanager
    def _tx(self):
        with self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            try:
                yield c
                c.execute("COMMIT")
            except Exception:
                c.execute("ROLLBACK")
                raise

    # ------------------------------------------------------------------ setup
    def init_pots(self, pots: Optional[dict] = None) -> None:
        pots = pots or DEFAULT_POTS
        total = sum(p["amount"] for p in pots.values())
        if total > self.total + 1e-9:
            raise BudgetError(f"pots ({total}) exceed the total budget ({self.total})")
        with self._tx() as c:
            if c.execute("SELECT COUNT(*) FROM pots").fetchone()[0]:
                raise BudgetError("pots already initialised")
            for name, p in pots.items():
                if p["unlock"] not in PHASES:
                    raise BudgetError(f"unknown phase {p['unlock']}")
                c.execute("INSERT INTO pots VALUES (?,?,?,?)", (name, p["amount"], int(p["protected"]), p["unlock"]))
            c.execute("INSERT OR REPLACE INTO meta VALUES ('phase', 'setup')")

    def phase(self) -> str:
        with self._conn() as c:
            row = c.execute("SELECT value FROM meta WHERE key='phase'").fetchone()
        return row[0] if row else "setup"

    def advance_phase(self, phase: str) -> None:
        if phase not in PHASES:
            raise BudgetError(phase)
        with self._tx() as c:
            cur = c.execute("SELECT value FROM meta WHERE key='phase'").fetchone()[0]
            if PHASES.index(phase) < PHASES.index(cur):
                raise BudgetError(f"cannot move back from {cur} to {phase}")
            c.execute("UPDATE meta SET value=? WHERE key='phase'", (phase,))

    # ------------------------------------------------------------ accounting
    @staticmethod
    def _committed(c, pot: str) -> float:
        reserved = c.execute("SELECT COALESCE(SUM(max_cost),0) FROM reservations WHERE pot=? AND status='reserved'",
                             (pot,)).fetchone()[0]
        settled = c.execute("SELECT COALESCE(SUM(actual),0) FROM reservations WHERE pot=? AND status='settled'",
                            (pot,)).fetchone()[0]
        return reserved + settled

    def available(self, pot: str) -> float:
        with self._conn() as c:
            row = c.execute("SELECT amount FROM pots WHERE name=?", (pot,)).fetchone()
            if row is None:
                raise BudgetError(f"unknown pot {pot}")
            return row[0] - self._committed(c, pot)

    def reserve(self, pot: str, job: str, max_cost: float, rate_per_hour: Optional[float] = None,
                note: str = "") -> Reservation:
        """Atomically reserve `max_cost`. Raises BudgetError if the pot cannot cover it."""
        if max_cost <= 0:
            raise BudgetError("reservation must be positive")
        with self._tx() as c:
            row = c.execute("SELECT amount, protected, unlock FROM pots WHERE name=?", (pot,)).fetchone()
            if row is None:
                raise BudgetError(f"unknown pot {pot}")
            amount, protected, unlock = row
            phase = c.execute("SELECT value FROM meta WHERE key='phase'").fetchone()[0]
            if PHASES.index(phase) < PHASES.index(unlock):
                raise BudgetError(f"pot '{pot}' is locked until phase '{unlock}' (now '{phase}')")
            avail = amount - self._committed(c, pot)
            if max_cost > avail + 1e-9:
                raise BudgetError(f"pot '{pot}' has ${avail:.2f} available; job '{job}' needs up to ${max_cost:.2f}")
            rid = uuid.uuid4().hex[:12]
            c.execute("INSERT INTO reservations VALUES (?,?,?,?,?,?,?,?,?,?)",
                      (rid, pot, job, max_cost, "reserved", None, None, time.time(), None, note))
        max_rt = None
        if rate_per_hour:
            max_rt = 0.95 * max_cost / rate_per_hour * 3600.0  # stop before the allowance is used up
        return Reservation(rid, pot, job, max_cost, max_rt)

    def settle(self, reservation_id: str, actual: float, breakdown: Optional[dict] = None,
               failed: bool = False) -> None:
        """Record the actual cost. Overruns are charged in full (and flagged)."""
        breakdown = dict(breakdown or {})
        for k in breakdown:
            if k not in CATEGORIES:
                raise BudgetError(f"unknown cost category {k}")
        if failed:
            breakdown = {"failed": actual, **{f"_{k}": v for k, v in breakdown.items()}}
        with self._tx() as c:
            row = c.execute("SELECT status, max_cost FROM reservations WHERE id=?", (reservation_id,)).fetchone()
            if row is None or row[0] != "reserved":
                raise BudgetError(f"reservation {reservation_id} is not open")
            note = "OVERRUN" if actual > row[1] + 1e-9 else ""
            c.execute("UPDATE reservations SET status='settled', actual=?, breakdown=?, settled=?, "
                      "note=note || ? WHERE id=?",
                      (actual, json.dumps(breakdown), time.time(), note, reservation_id))

    def adjust(self, reservation_id: str, new_actual: float, reason: str, breakdown: Optional[dict] = None) -> float:
        """Correct a settled charge after reconciling with the provider's bill (audited).

        Returns the previous amount. The correction can raise or lower the charge, but a
        raise is refused if it would overdraw the pot."""
        with self._tx() as c:
            row = c.execute("SELECT status, actual, pot FROM reservations WHERE id=?", (reservation_id,)).fetchone()
            if row is None or row[0] != "settled":
                raise BudgetError(f"reservation {reservation_id} is not settled")
            old, pot = row[1], row[2]
            if new_actual > old:
                amount = c.execute("SELECT amount FROM pots WHERE name=?", (pot,)).fetchone()[0]
                if self._committed(c, pot) - old + new_actual > amount + 1e-9:
                    raise BudgetError(f"adjustment would overdraw pot '{pot}'")
            bd = json.dumps(breakdown or {"gpu": new_actual})
            c.execute("UPDATE reservations SET actual=?, breakdown=?, note=note || ? WHERE id=?",
                      (new_actual, bd, f" ADJUSTED({old:.4f}->{new_actual:.4f})", reservation_id))
            c.execute("INSERT INTO adjustments VALUES (?,?,?,?,?)",
                      (time.time(), reservation_id, old, new_actual, reason))
        return old

    def adjustments(self) -> list[dict]:
        with self._conn() as c:
            return [dict(zip(("ts", "reservation", "old_actual", "new_actual", "reason"), r))
                    for r in c.execute("SELECT * FROM adjustments")]

    def release(self, reservation_id: str) -> None:
        with self._tx() as c:
            c.execute("UPDATE reservations SET status='released', actual=0 WHERE id=? AND status='reserved'",
                      (reservation_id,))

    def record_expense(self, pot: str, job: str, amount: float, category: str, note: str = "") -> None:
        """Charges with no prior job (e.g. a storage bill or late billing)."""
        with self._tx() as c:
            rid = uuid.uuid4().hex[:12]
            c.execute("INSERT INTO reservations VALUES (?,?,?,?,?,?,?,?,?,?)",
                      (rid, pot, job, amount, "settled", amount, json.dumps({category: amount}),
                       time.time(), time.time(), note))

    def transfer(self, src: str, dst: str, amount: float, reason: str) -> None:
        with self._tx() as c:
            rows = {r[0]: r for r in c.execute("SELECT name, amount, protected, unlock FROM pots")}
            if src not in rows or dst not in rows:
                raise BudgetError("unknown pot")
            phase = c.execute("SELECT value FROM meta WHERE key='phase'").fetchone()[0]
            if rows[src][2] and PHASES.index(phase) < PHASES.index("final"):
                raise BudgetError(f"'{src}' is protected; its money cannot be moved before the final phase")
            if amount > rows[src][1] - self._committed(c, src) + 1e-9:
                raise BudgetError(f"'{src}' does not have ${amount:.2f} free")
            c.execute("UPDATE pots SET amount=amount-? WHERE name=?", (amount, src))
            c.execute("UPDATE pots SET amount=amount+? WHERE name=?", (amount, dst))
            c.execute("INSERT INTO transfers VALUES (?,?,?,?,?)", (time.time(), src, dst, amount, reason))

    # ---------------------------------------------------------------- reports
    def spent(self, pot: Optional[str] = None) -> float:
        with self._conn() as c:
            q = "SELECT COALESCE(SUM(actual),0) FROM reservations WHERE status='settled'"
            args: tuple = ()
            if pot:
                q += " AND pot=?"
                args = (pot,)
            return c.execute(q, args).fetchone()[0]

    def job_cost(self, job_prefix: str) -> float:
        with self._conn() as c:
            return c.execute("SELECT COALESCE(SUM(actual),0) FROM reservations WHERE status='settled' AND job LIKE ?",
                             (job_prefix + "%",)).fetchone()[0]

    def report(self) -> dict:
        with self._conn() as c:
            pots = {}
            for name, amount, protected, unlock in c.execute("SELECT * FROM pots"):
                spent = c.execute("SELECT COALESCE(SUM(actual),0) FROM reservations WHERE pot=? AND status='settled'",
                                  (name,)).fetchone()[0]
                held = c.execute("SELECT COALESCE(SUM(max_cost),0) FROM reservations WHERE pot=? "
                                 "AND status='reserved'", (name,)).fetchone()[0]
                pots[name] = {"allocated": round(amount, 4), "spent": round(spent, 4), "reserved": round(held, 4),
                              "available": round(amount - spent - held, 4), "protected": bool(protected),
                              "unlock": unlock}
            cats = {k: 0.0 for k in CATEGORIES}
            for (b,) in c.execute("SELECT breakdown FROM reservations WHERE status='settled'"):
                for k, v in json.loads(b or "{}").items():
                    if k in cats:
                        cats[k] += v
            transfers = [dict(zip(("ts", "src", "dst", "amount", "reason"), r))
                         for r in c.execute("SELECT * FROM transfers")]
            phase = c.execute("SELECT value FROM meta WHERE key='phase'").fetchone()
        return {"total_budget": self.total, "phase": phase[0] if phase else None,
                "spent": round(sum(p["spent"] for p in pots.values()), 4), "pots": pots,
                "by_category": {k: round(v, 4) for k, v in cats.items()}, "transfers": transfers}


# --------------------------------------------------------------------------
# Cost model (rates must be checked against the provider's current pricing
# during calibration; these are placeholders, not quotes)
# --------------------------------------------------------------------------
@dataclass
class CostModel:
    gpu_per_hour: float
    cpu_core_per_hour: float = 0.0
    mem_gb_per_hour: float = 0.0
    cpu_cores: float = 4.0
    mem_gb: float = 32.0

    @property
    def rate_per_hour(self) -> float:
        return self.gpu_per_hour + self.cpu_core_per_hour * self.cpu_cores + self.mem_gb_per_hour * self.mem_gb

    def cost(self, runtime_s: float) -> dict:
        h = runtime_s / 3600.0
        return {"gpu": self.gpu_per_hour * h, "cpu": self.cpu_core_per_hour * self.cpu_cores * h,
                "memory": self.mem_gb_per_hour * self.mem_gb * h}

    def max_cost(self, tokens: float, tokens_per_second: float, overhead_s: float = 120.0,
                 safety: float = 1.25) -> float:
        return safety * (tokens / tokens_per_second + overhead_s) / 3600.0 * self.rate_per_hour


def consolidation_token_budget(baseline_pot_available: float, lineage_training_cost: float,
                               cost_per_token_winner: float, consolidation_pot_available: float,
                               margin: float = 0.10) -> dict:
    """FIX 1: size consolidation so that the FLOP-matched baseline fits its pot.

    The baseline must match the winner's lineage training *plus* consolidation,
    so it costs roughly lineage + consolidation (same FLOPs ~ same GPU time).
    """
    usable = baseline_pot_available * (1 - margin) - lineage_training_cost
    usable = min(usable, consolidation_pot_available)
    if usable <= 0:
        raise BudgetError("the winner's lineage already costs more than the baseline pot can match")
    return {"consolidation_dollars": usable, "consolidation_tokens": int(usable / cost_per_token_winner)}
