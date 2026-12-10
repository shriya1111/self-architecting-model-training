"""Verification items 11, 12 and FIX 1 (budget ledger)."""
import multiprocessing as mp

import pytest

from experiments.budget import (DEFAULT_POTS, BudgetError, CostModel, Ledger,
                                consolidation_token_budget)


def make(tmp_path):
    led = Ledger(tmp_path / "ledger.sqlite")
    led.init_pots()
    return led


def test_pots_sum_to_150(tmp_path):
    assert sum(p["amount"] for p in DEFAULT_POTS.values()) == 150.0
    led = make(tmp_path)
    assert led.report()["spent"] == 0


def test_reserve_settle_and_overspend(tmp_path):
    led = make(tmp_path)
    led.advance_phase("exploration")
    r = led.reserve("exploration", "cand_1/T1", 10.0, rate_per_hour=4.0)
    assert r.max_runtime_s == pytest.approx(0.95 * 10 / 4 * 3600)
    with pytest.raises(BudgetError):
        led.reserve("exploration", "cand_2/T1", 30.0)  # only 25 free while 10 is held
    led.settle(r.id, 3.0, {"gpu": 2.8, "cpu": 0.1, "memory": 0.1})
    assert led.available("exploration") == pytest.approx(32.0)
    rep = led.report()
    assert rep["by_category"]["gpu"] == pytest.approx(2.8)


def test_protected_pots_locked_and_unmovable(tmp_path):
    led = make(tmp_path)
    led.advance_phase("exploration")
    for pot in ("consolidation", "baseline", "final_eval"):
        with pytest.raises(BudgetError):
            led.reserve(pot, "sneaky", 1.0)
        with pytest.raises(BudgetError):
            led.transfer(pot, "exploration", 1.0, "need more search")
    led.advance_phase("frozen")
    led.reserve("consolidation", "consolidate", 5.0)
    with pytest.raises(BudgetError):
        led.advance_phase("exploration")  # no going back


def test_failed_jobs_and_expenses_are_tracked(tmp_path):
    led = make(tmp_path)
    r = led.reserve("reserve", "oops", 1.0)
    led.settle(r.id, 0.4, {"gpu": 0.4}, failed=True)
    led.record_expense("storage", "volume_dec", 0.5, "storage")
    rep = led.report()
    assert rep["by_category"]["failed"] == pytest.approx(0.4)
    assert rep["by_category"]["storage"] == pytest.approx(0.5)
    assert rep["spent"] == pytest.approx(0.9)


def _grab(path, q):
    led = Ledger(path)
    try:
        led.reserve("exploration", "racer", 20.0)
        q.put("ok")
    except BudgetError:
        q.put("refused")


def test_concurrent_jobs_cannot_reserve_same_funds(tmp_path):
    led = make(tmp_path)
    led.advance_phase("exploration")
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_grab, args=(str(tmp_path / "ledger.sqlite"), q)) for _ in range(6)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(60)
    results = sorted(q.get() for _ in procs)
    assert results.count("ok") == 1  # $35 pot: only one $20 reservation can fit
    assert led.available("exploration") == pytest.approx(15.0)


def test_consolidation_fits_inside_baseline_pot():
    """FIX 1: consolidation + winner lineage training must fit in the baseline pot."""
    cpt = 1e-7  # $ per token
    plan = consolidation_token_budget(baseline_pot_available=35.0, lineage_training_cost=4.0,
                                      cost_per_token_winner=cpt, consolidation_pot_available=35.0)
    assert plan["consolidation_dollars"] + 4.0 <= 35.0 * 0.9 + 1e-9
    with pytest.raises(BudgetError):
        consolidation_token_budget(35.0, 40.0, cpt, 35.0)


def test_cost_model():
    cm = CostModel(gpu_per_hour=2.0, cpu_core_per_hour=0.05, mem_gb_per_hour=0.01, cpu_cores=4, mem_gb=10)
    assert cm.rate_per_hour == pytest.approx(2.3)
    assert sum(cm.cost(3600).values()) == pytest.approx(2.3)
    assert cm.max_cost(1e6, 1e6 / 3600, overhead_s=0, safety=1.0) == pytest.approx(2.3)
