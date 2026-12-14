"""GPU selection by tokens per dollar, full-cost billing, state restore and the data lock."""
import pytest

from data_pipeline.prepare import active_sources
from evolution.archive import Archive, Candidate
from experiments.budget import CostModel, Ledger
from experiments.progressive_evaluation import DataMismatchError, JobError, Search, SearchConfig, StagePaused
from tests.conftest import tiny_spec


class FakeExecutor:
    """Pretends to be Modal: throughput depends on the GPU each job asks for."""

    idle_billing_s = 2

    def __init__(self, tps, fail_kind=None, fingerprint="data-A"):
        self.tps, self.fail_kind, self.fingerprint = tps, fail_kind, fingerprint
        self.gpu = "L40S"
        self.jobs = []

    def run(self, job):
        self.jobs.append(dict(job))
        if job["kind"] == self.fail_kind:
            raise RuntimeError("container crashed")
        m = {"val_loss": 3.0, "retention_loss": 3.1}
        base = {"data_fingerprint": self.fingerprint}
        if job["kind"] == "calibrate":
            return {**base, "tokens_per_s": self.tps[job["gpu"]], "eval_seconds": 5, "load_seconds": 5,
                    "save_seconds": 5, "metrics": m, "peak_mem_gb": 20, "ckpt_bytes": 7e9}
        if job["kind"] == "evaluate":
            return {**base, "metrics": m}
        if job["kind"] == "bench":
            return {**base, "bench": {"tokens_per_s": 1000.0, "peak_mem_gb": 10.0}}
        hs = job.get("eval_at") or [job["tokens"]]
        out = {**base, "evals": {str(h): dict(m) for h in hs}, "trained_tokens": job["tokens"],
               "train_flops": 1.0}
        if job.get("bench"):
            out["bench"] = {"tokens_per_s": getattr(self, "cand_tps", 1000.0), "peak_mem_gb": 10.0}
        return out

    # detached interface: submit returns a call id, poll returns None while "running"
    def submit(self, job):
        cid = f"call-{len(self.jobs)}"
        self.pending = getattr(self, "pending", {})
        self.pending[cid] = job
        return cid

    def poll(self, call_id, timeout=30.0):
        if getattr(self, "stay_running", 0) > 0:
            self.stay_running -= 1
            return None
        return self.run(self.pending[call_id])

    def delete_checkpoint(self, p):
        pass

    def drop_optimizer_state(self, p):
        pass


RATES = {"cpu_core_per_hour": 0.04716, "mem_gb_per_hour": 0.007992}


def make_search(tmp_path, ex, **kw):
    led = Ledger(tmp_path / "ledger.sqlite")
    try:
        led.init_pots()
    except Exception:
        pass
    arch = Archive(tmp_path / "archive.jsonl")
    cms = {g: CostModel(gpu_per_hour=r, cpu_cores=4, mem_gb=32, **RATES)
           for g, r in {"L40S": 1.9908, "H100": 4.2912}.items()}
    cfg = SearchConfig(t1_tokens=1000, t2_tokens=1000, t3_tokens=1000, **kw)
    s = Search(tmp_path, led, arch, ex, None, cms, cfg, 1000.0, gpu="L40S",
               cpu_cost_model=CostModel(gpu_per_hour=0, cpu_cores=4, mem_gb=32, **RATES))
    if "root" not in arch:
        spec = tiny_spec()
        arch.put(Candidate(id="root", spec=spec.to_dict(), fingerprint=spec.fingerprint(), status="root",
                           checkpoint="ckpt/root", params=1000, inference_flops_per_token=1.0))
    return s


def test_cost_model_includes_cpu_and_ram():
    cm = CostModel(gpu_per_hour=1.9908, cpu_cores=4, mem_gb=32, **RATES)
    assert cm.rate_per_hour == pytest.approx(1.9908 + 4 * 0.04716 + 32 * 0.007992)


@pytest.mark.parametrize("tps,expected", [({"L40S": 20000, "H100": 36000}, "L40S"),   # H100 1.8x faster, ~1.94x full price
                                          ({"L40S": 20000, "H100": 60000}, "H100")])  # 3x faster wins
def test_calibration_picks_most_tokens_per_dollar(tmp_path, tps, expected):
    ex = FakeExecutor(tps)
    s = make_search(tmp_path, ex)
    cal = s.calibrate(n_seeds=2)
    assert cal["selected_gpu"] == expected and s.gpu == expected and ex.gpu == expected
    bench = cal["benchmarks"]
    assert set(bench) == {"L40S", "H100"}
    assert bench[expected]["tokens_per_dollar"] == max(b["tokens_per_dollar"] for b in bench.values())
    # every job after the benchmark ran on the chosen GPU
    assert all(j["gpu"] == expected for j in ex.jobs if not j["job_id"].startswith("calibrate/throughput"))
    # both benchmarks were billed at their own rate (GPU + CPU + RAM), plus idle time
    assert s.ledger.report()["pots"]["calibration"]["spent"] > 0
    # a later stage (new process) restores the choice and the measured throughput
    s2 = make_search(tmp_path, FakeExecutor(tps))
    assert s2.gpu == expected and s2.tokens_per_s == tps[expected]


def test_failed_jobs_are_charged(tmp_path):
    s = make_search(tmp_path, FakeExecutor({"L40S": 1, "H100": 1}, fail_kind="evaluate"))
    s.ledger.advance_phase("calibration")
    with pytest.raises(RuntimeError):
        s.run("calibration", {"job_id": "x", "kind": "evaluate"}, 0.5)
    rep = s.ledger.report()
    assert rep["by_category"]["failed"] > 0 and rep["pots"]["calibration"]["reserved"] == 0


def test_data_lock(tmp_path):
    ex = FakeExecutor({"L40S": 1, "H100": 1}, fingerprint="data-A")
    s = make_search(tmp_path, ex)
    s.ledger.advance_phase("calibration")
    s.run("calibration", {"job_id": "a", "kind": "evaluate"}, 0.5)
    assert s.state["data_fingerprint"] == "data-A"
    ex.fingerprint = "data-B"      # e.g. code data added before exploration: allowed, calibration redone
    s.run("calibration", {"job_id": "b", "kind": "evaluate"}, 0.5)
    assert s.state["data_fingerprint"] == "data-B" and "calibration" not in s.state
    s.ledger.advance_phase("exploration")
    ex.fingerprint = "data-C"      # after exploration started: refused
    with pytest.raises(DataMismatchError):
        s.run("exploration", {"job_id": "c", "kind": "evaluate"}, 0.5)


def test_cpu_jobs_billed_without_gpu(tmp_path):
    ex = FakeExecutor({"L40S": 1, "H100": 1})
    s = make_search(tmp_path, ex)
    s.run("storage", {"job_id": "prep", "kind": "evaluate"}, 0.3, gpu="cpu")
    assert ex.jobs[-1]["gpu"] == "cpu"
    assert s.ledger.report()["by_category"]["gpu"] == 0


def test_storage_usage_tracked_and_charged(tmp_path):
    s = make_search(tmp_path, FakeExecutor({"L40S": 1, "H100": 1}))
    s.state["storage"] = {"files": {"a": 100 * 2**30}, "last_accounted": 0.0}
    s.account_storage()           # price unknown: usage tracked, nothing charged
    assert s.state["storage"]["gib_hours"] > 0 and s.ledger.spent("storage") == 0
    s.storage_per_gb_month = 0.09
    s.account_storage()           # 100 GiB is inside the 1 TiB free allowance: still nothing
    assert s.ledger.spent("storage") == 0 and s.state["storage"]["current_gib"] == pytest.approx(100)
    s.cfg.storage_free_gib = 10   # beyond the allowance: charged for the excess only
    s.state["storage"]["last_accounted"] = 0.0
    s.account_storage()
    assert s.ledger.spent("storage") > 0


def test_code_source_disabled_renormalises_shares():
    cfg = {"sources": {"general": {"share": 0.6}, "math": {"share": 0.2},
                       "code": {"share": 0.15, "enabled": False}, "science": {"share": 0.05}}}
    a = active_sources(cfg)
    assert set(a) == {"general", "math", "science"}
    assert sum(v["share"] for v in a.values()) == pytest.approx(1.0)
    assert a["general"]["share"] == pytest.approx(0.6 / 0.85)


def test_interrupted_stage_resumes_without_paying_twice(tmp_path):
    ex = FakeExecutor({"L40S": 1, "H100": 1})
    s = make_search(tmp_path, ex)
    s.ledger.advance_phase("calibration")
    ex.stay_running = 10**6                      # the remote job is still running ...
    s.deadline = 0.0                             # ... and the CLI's time is up
    with pytest.raises(StagePaused):
        s.run("calibration", {"job_id": "long", "kind": "evaluate"}, 0.5)
    assert s.ledger.report()["pots"]["calibration"]["reserved"] == 0.5   # still held, not lost

    # a new CLI process (e.g. after the laptop slept) reattaches to the same call
    ex2 = FakeExecutor({"L40S": 1, "H100": 1})
    ex2.pending = ex.pending
    s2 = make_search(tmp_path, ex2)
    out = s2.run("calibration", {"job_id": "long", "kind": "evaluate"}, 0.5)
    assert out["metrics"]["val_loss"] == 3.0
    rep = s2.ledger.report()["pots"]["calibration"]
    assert rep["reserved"] == 0 and 0 < rep["spent"] < 0.5
    n_jobs = len(ex2.jobs)
    again = s2.run("calibration", {"job_id": "long", "kind": "evaluate"}, 0.5)   # finished: reused
    assert again == out and len(ex2.jobs) == n_jobs
    assert s2.ledger.report()["pots"]["calibration"]["spent"] == rep["spent"]


def test_failed_job_is_not_retried_silently(tmp_path):
    s = make_search(tmp_path, FakeExecutor({"L40S": 1, "H100": 1}, fail_kind="evaluate"))
    s.ledger.advance_phase("calibration")
    with pytest.raises(JobError):
        s.run("calibration", {"job_id": "bad", "kind": "evaluate"}, 0.5)
    with pytest.raises(JobError):   # re-running the stage does not pay for the same failure again
        s.run("calibration", {"job_id": "bad", "kind": "evaluate"}, 0.5)
    assert s.ledger.report()["by_category"]["failed"] > 0


def test_same_proposal_is_the_same_candidate(tmp_path):
    from architect.proposal_validator import Proposal
    s = make_search(tmp_path, FakeExecutor({"L40S": 1, "H100": 1}))
    root = s.archive.get("root")
    root.params = 10**9
    s.archive.put(root)
    p = Proposal(kind="modify", parent="root", ops=[{"op": "set_mlp_width", "node": "block_1", "width": 192}])
    c1 = s.t0(p, None, 1)
    c2 = s.t0(Proposal.model_validate(p.model_dump()), None, 1)   # e.g. a resumed stage
    assert c1 is not None and c2.id == c1.id
    assert sum(1 for c in s.archive.all() if c.id.startswith("cand")) == 1


def test_resumed_exploration_does_not_double_count(tmp_path):
    """Re-running a stage after a pause must not add a finished candidate's tokens again."""
    from architect.proposal_validator import Proposal

    class TrainingFake(FakeExecutor):
        def run(self, job):
            out = super().run(job)
            if job["kind"] in ("heal", "extend"):
                out["loss_curve"] = []
            if job["kind"] == "heal":
                out.update(point_A={"val_loss": 3.0, "retention_loss": 3.1}, params=1000,
                           inference_flops_per_token=1.0, migration={"label": "exact", "notes": []},
                           loss_curve=[], spec=job.get("spec"))
            return out

    s = make_search(tmp_path, TrainingFake({"L40S": 1, "H100": 1}))
    from model.graph_validator import estimate
    root = s.archive.get("root")
    root.params = 10**9
    root.inference_flops_per_token = estimate(tiny_spec(), s.cfg.flops_seq_len).flops_per_token_fwd
    root.evaluations["current"] = {"val_loss": 3.0, "retention_loss": 3.1}
    s.archive.put(root)
    s.state["threshold"] = 0.01
    s.ledger.advance_phase("exploration")
    p = Proposal(kind="modify", parent="root", ops=[{"op": "set_mlp_width", "node": "block_1", "width": 192}])
    c = s.evaluate_candidate(s.t0(p, None, 1), promote_best=True)
    tokens, cost = c.tokens_trained, c.cost
    assert tokens > 0
    again = s.evaluate_candidate(s.t0(Proposal.model_validate(p.model_dump()), None, 1), promote_best=True)
    assert again.tokens_trained == tokens and again.cost == cost
    assert s.lineage_offset(again.id) == tokens


def test_comparisons_and_replicates(tmp_path):
    """Promoted candidates get gaps vs the original model, compute-matched gaps and seed replicates."""
    from architect.proposal_validator import Proposal
    from model.graph_validator import estimate

    class GoodFake(FakeExecutor):
        """Candidates are 0.05 better than controls at every evaluation."""
        def run(self, job):
            out = super().run(job)
            if job["kind"] in ("heal", "extend"):
                out["loss_curve"] = []
                if job["kind"] == "heal" or "cand_" in job["job_id"]:
                    for v in out["evals"].values():
                        v["val_loss"] -= 0.05
            if job["kind"] == "heal":
                out.update(point_A={"val_loss": 3.0, "retention_loss": 3.1}, params=1000,
                           inference_flops_per_token=self.flops, migration={"label": "exact", "notes": []},
                           tokens_per_s=1234.0, train_flops_per_token=3.0)
            return out

    ex = GoodFake({"L40S": 1, "H100": 1})
    ex.flops = estimate(tiny_spec(), 1024).flops_per_token_fwd   # same cost as the parent
    s = make_search(tmp_path, ex)
    root = s.archive.get("root")
    root.params = 10**9
    root.inference_flops_per_token = estimate(tiny_spec(), s.cfg.flops_seq_len).flops_per_token_fwd
    root.evaluations["current"] = {"val_loss": 3.0, "retention_loss": 3.1}
    s.archive.put(root)
    s.state["threshold"] = 0.01
    s.ledger.advance_phase("exploration")
    p = Proposal(kind="modify", parent="root", ops=[{"op": "set_mlp_width", "node": "block_1", "width": 192}])
    c = s.evaluate_candidate(s.t0(p, None, 1), promote_best=True)
    assert c.status == "promoted"
    ev = c.evaluations
    assert ev["vs_root"]["B"]["val_loss"] == pytest.approx(-0.05)
    assert set(ev["compute_matched"]) == {"B", "C"}
    assert {"flops_ratio", "control_tokens", "gap_val_loss"} <= set(ev["compute_matched"]["C"])
    assert len(ev["replicates"]) == 2 and ev["validated"] is True
    assert ev["throughput_tokens_per_s"] == 1234.0
    # rejected candidates keep their weights (only optimizer state is dropped)
    s.state["threshold"] = 1.0
    p2 = Proposal(kind="modify", parent="root", ops=[{"op": "add_skip", "src": "block_0", "dst": "block_3"}])
    c2 = s.evaluate_candidate(s.t0(p2, None, 1), promote_best=False)
    assert c2.status == "rejected" and c2.checkpoint is not None


def test_architect_call_survives_pause_without_paying_twice(tmp_path):
    """A paused stage reattaches to the same architect call: one reservation, one charge."""
    from architect.external_controller import ModalArchitect

    s = make_search(tmp_path, FakeExecutor({"L40S": 1, "H100": 1}))
    calls = {"n": 0, "ready": False}

    class SlowArchitect(ModalArchitect):
        def start(self, *a, **k):
            calls["n"] += 1
            h = super().start(*a, **k)
            h.pop("text", None)
            h["call_id"] = "arch-1"
            return h

        def finish(self, handle, timeout=30.0):
            if not calls["ready"]:
                return None
            handle["text"] = '{"proposals": [{"kind": "no_change"}]}'
            return super().finish(handle, timeout)

    s.architect = SlowArchitect(s.ledger, gpu_per_hour=2.0, max_cost_per_call=0.4,
                                backend=lambda *a: "unused")
    s.ledger.advance_phase("exploration")
    parent = s.archive.get("root")
    plan = {}
    s.deadline = 0.0
    with pytest.raises(StagePaused):
        s.ask_architect(plan, parent, {}, "architect/1/b")
    assert s.ledger.report()["pots"]["architect_api"]["reserved"] == 0.4
    s.deadline = None
    calls["ready"] = True
    props = s.ask_architect(plan, parent, {}, "architect/1/b")
    assert props[0].kind == "no_change" and calls["n"] == 1
    pot = s.ledger.report()["pots"]["architect_api"]
    assert pot["reserved"] == 0 and pot["spent"] <= 0.4
    import sqlite3
    rows = list(sqlite3.connect(s.ledger.path).execute(
        "SELECT status FROM reservations WHERE pot='architect_api'"))
    assert rows == [("settled",)]   # exactly one reservation, settled once


def test_normalize_architect_aliases():
    from evolution.mutation import check_op, describe_op, normalize_op
    op, notes = normalize_op({"op": "add_parallel_branch", "src": "block_0", "dst": "block_2", "id": "b",
                              "type": "mlp-only", "intermediate_dim": 1536, "comment": "x"})
    assert op["type"] == "mlp" and "comment" not in op and len(notes) == 2
    check_op(op)
    op, notes = normalize_op({"op": "set_mlp_width", "node": "block_1", "width": 4096, "method": "grow"})
    assert op["method"] == "duplicate"
    op, notes = normalize_op({"op": "set_hidden_dim", "nodes": ["block_1"], "dim": 1280, "keep_idx": [0, 1]})
    assert "keep_idx" not in op
    assert "parallel mlp branch" in describe_op({"op": "add_parallel_branch", "src": "a", "dst": "b", "id": "c",
                                                 "type": "mlp"})


def test_efficiency_candidate_promoted_and_validated(tmp_path):
    """A cheaper candidate that is no worse than its control (within noise) is an efficiency win."""
    from architect.proposal_validator import Proposal
    from model.graph_validator import estimate

    class EqualFake(FakeExecutor):
        def run(self, job):
            out = super().run(job)
            if job["kind"] in ("heal", "extend"):
                out["loss_curve"] = []
            if job["kind"] == "heal":
                out.update(point_A={"val_loss": 3.0, "retention_loss": 3.1}, params=900,
                           inference_flops_per_token=self.flops * 0.9, migration={"label": "approximate", "notes": []},
                           tokens_per_s=1500.0, train_flops_per_token=3.0)
            return out

    ex = EqualFake({"L40S": 1, "H100": 1})
    ex.flops = estimate(tiny_spec(), 1024).flops_per_token_fwd
    ex.cand_tps = 1100.0           # measured 10% faster than the parent
    s = make_search(tmp_path, ex)
    root = s.archive.get("root")
    root.params = 10**9
    root.inference_flops_per_token = ex.flops
    root.evaluations["current"] = {"val_loss": 3.0, "retention_loss": 3.1}
    s.archive.put(root)
    s.state["threshold"] = 0.01
    s.ledger.advance_phase("exploration")
    p = Proposal(kind="modify", parent="root", ops=[{"op": "set_mlp_width", "node": "block_1", "width": 64}])
    c = s.evaluate_candidate(s.t0(p, None, 1), promote_best=False)
    assert c.status == "promoted" and c.evaluations["win_type"] == "efficiency"
    assert c.evaluations["efficiency"]["flops_vs_parent"] == pytest.approx(0.9)
    assert c.evaluations["measured_efficiency"]["inference_speedup"] == pytest.approx(1.1)
    assert c.evaluations["validated"] is True and "preliminary" in c.status_reason
    assert c.evaluations["diagnosis"]["category"] == "efficiency"
    # same FLOP saving, but the GPU is not actually faster: not an efficiency win
    ex.cand_tps = 1000.0
    p2 = Proposal(kind="modify", parent="root", ops=[{"op": "set_mlp_width", "node": "block_2", "width": 64}])
    c2 = s.evaluate_candidate(s.t0(p2, None, 1), promote_best=False)
    assert c2.status == "rejected" and "not realised" in c2.status_reason


def test_reconcile_estimate_and_ledger_adjust(tmp_path):
    from datetime import datetime, timezone
    from experiments.reconcile import estimate_architect_call, summarize
    led = Ledger(tmp_path / "l.sqlite")
    led.init_pots()
    r = led.reserve("architect_api", "architect/x", 0.4)
    led.settle(r.id, 0.4, {"gpu": 0.4}, failed=True)
    # an hour bucket in the past: 600 L40S-seconds billed, of which another call used 400 s
    t0 = datetime(2026, 1, 1, 10, tzinfo=timezone.utc).timestamp()
    rows = [{"description": "evolving-neural-architecture", "interval_start": "2026-01-01T10:00:00+00:00",
             "resource": "L40S", "cost": str(600 / 3600 * 2.0)},
            {"description": "other-app", "interval_start": "2026-01-01T10:00:00+00:00", "resource": "L40S",
             "cost": "5.0"}]
    assert summarize(rows)["total"] == pytest.approx(600 / 3600 * 2.0, abs=1e-4)
    est = estimate_architect_call(rows, t0 + 60, [{"started": t0 + 1200, "seconds": 400}], 2.0, 3.0)
    assert est["call_gpu_seconds"] == pytest.approx(200, abs=0.5)
    assert est["call_cost_full_rate"] == pytest.approx(200 / 3600 * 3.0, abs=1e-3)
    old = led.adjust(r.id, est["call_cost_full_rate"], "reconciled")
    assert old == pytest.approx(0.4)
    assert led.spent("architect_api") == pytest.approx(est["call_cost_full_rate"], abs=1e-6)
    assert led.adjustments()[0]["old_actual"] == pytest.approx(0.4)
    with pytest.raises(Exception):
        led.adjust(r.id, 100.0, "too much")   # would overdraw the pot


def test_evolution_report_renders(tmp_path):
    """The narrative report and charts are produced from the archive and architect log."""
    import json as _json
    from architect.proposal_validator import Proposal
    from visualization.evolution_report import render_report
    s = make_search(tmp_path, FakeExecutor({"L40S": 1, "H100": 1}))
    root = s.archive.get("root")
    root.params = 10**9
    s.archive.put(root)
    p = Proposal(kind="modify", parent="root", expected_benefit="test idea", reasoning="because",
                 ops=[{"op": "add_parallel_branch", "src": "block_0", "dst": "block_2", "id": "br", "type": "mlp-only"}])
    s.t0(p, None, 1)
    (tmp_path / "architect_log.jsonl").write_text(_json.dumps({
        "time": 1e9, "parent": "root", "cost": 0.1, "seconds": 90,
        "response": _json.dumps({"observations": "block 13 is underused",
                                 "proposals": [p.model_dump()]})}) + "\n")
    out = render_report(tmp_path, s.archive, {"threshold": 0.0038}, s.ledger.report())
    md = (tmp_path / "report" / "architect_actions.md").read_text()
    assert "block 13 is underused" in md and "add a parallel mlp branch br" in md and "because" in md
    assert out["architect_calls"] == 1 and (tmp_path / "report" / "evolution_report.html").exists()


def test_diagnosis_separates_transplant_healing_and_architecture():
    from evolution.archive import PointMetrics, PointPair
    from evolution.diagnosis import diagnose
    thr = 0.004

    def cand(a, b, c=None, status="rejected"):
        x = Candidate(id="x", parent_ids=["root"], spec=tiny_spec().to_dict(), fingerprint="f", status=status)
        for p, g in (("A", a), ("B", b), ("C", c)):
            if g is not None:
                x.points[p] = PointPair(candidate=PointMetrics(val_loss=3 + g), control=PointMetrics(val_loss=3.0),
                                        status="measured")
        return x
    assert diagnose(cand(0.10, 0.04, 0.003), thr)["category"] == "transplant_damage"     # healed
    assert diagnose(cand(0.10, 0.04, 0.02), thr)["category"] == "healing_incomplete"     # still closing
    assert diagnose(cand(0.10, 0.04, 0.039), thr)["category"] == "architecture_worse"    # stalled
    assert diagnose(cand(0.0, 0.0002, 0.0001), thr)["category"] == "no_effect"
    assert diagnose(cand(0.0, 0.01, 0.02), thr)["category"] == "architecture_worse"
    t0 = Candidate(id="y", parent_ids=["root"], spec=tiny_spec().to_dict(), fingerprint="f", status="rejected_t0",
                   status_reason="OpError: bad field")
    assert diagnose(t0, thr)["category"] == "invalid_spec"


def test_schema_constrains_ops_and_block_ids():
    from architect.schema import proposal_schema
    sch = proposal_schema(tiny_spec(), "root", 2, ["cand_1"])
    item = sch["properties"]["proposals"]["items"]
    ops = item["properties"]["ops"]["items"]["anyOf"]
    by_name = {o["properties"]["op"]["const"]: o for o in ops}
    assert by_name["add_parallel_branch"]["properties"]["type"]["enum"] == ["transformer", "attention", "mlp"]
    assert "block_3" in by_name["add_skip"]["properties"]["dst"]["enum"]
    assert "embedding" in by_name["add_skip"]["properties"]["src"]["enum"]
    assert by_name["add_loop"]["properties"]["iterations"]["maximum"] == 4
    assert all(o["additionalProperties"] is False for o in ops)


def test_novelty_rewards_mechanisms_not_size():
    from evolution.novelty import score as novelty_score
    from migration import layer_migration as L
    from migration import width_migration as W
    from migration.weight_transfer import fresh_state
    root = tiny_spec()
    sd = fresh_state(root)
    wider = W.widen_mlp(root, sd, "block_1", 192).spec                       # hyperparameter-style change
    looped = L.add_loop(root, sd, ["block_1", "block_2"], 2).spec              # new mechanism
    shared = L.share_weights(looped, fresh_state(looped), "block_3", "block_0").spec
    n_w = novelty_score(wider, root, [])["novelty_vs_root"]
    n_l = novelty_score(looped, root, [])["novelty_vs_root"]
    n_s = novelty_score(shared, root, [])
    assert n_w < n_l < n_s["novelty_vs_root"]
    assert set(n_s["mechanisms"]) >= {"recurrence", "weight sharing"}
    assert novelty_score(root, root, [])["novelty_vs_root"] == 0


def test_roles_pareto_and_branch_kinds(tmp_path):
    from evolution.archive import PointMetrics, PointPair
    s = make_search(tmp_path, FakeExecutor({"L40S": 1, "H100": 1}))
    s.state["threshold"] = 0.004
    root = s.archive.get("root")
    root.inference_flops_per_token = 100.0
    s.archive.put(root)

    def add(cid, gap_a, gap_b, nov, flops, status="rejected", diag="healing_incomplete"):
        c = Candidate(id=cid, parent_ids=["root"], spec=tiny_spec().to_dict(), fingerprint=cid, status=status,
                      branch=cid, checkpoint="ck", inference_flops_per_token=flops)
        c.points["A"] = PointPair(candidate=PointMetrics(val_loss=3 + gap_a), control=PointMetrics(val_loss=3.0),
                                  status="measured")
        c.points["B"] = PointPair(candidate=PointMetrics(val_loss=3 + gap_b), control=PointMetrics(val_loss=3.0),
                                  status="measured")
        c.evaluations.update(novelty={"novelty_vs_root": nov}, diagnosis={"category": diag})
        c.evaluations["role"] = s.role_of(c)
        s.archive.put(c)
        return c
    a = add("cand_a", 0.0, 0.001, 0.02, 100.0, diag="no_effect")        # conventional, level
    b = add("cand_b", 0.10, 0.03, 0.40, 110.0)                           # novel, recovering
    c = add("cand_c", 0.20, 0.15, 0.60, 120.0, diag="architecture_worse")
    assert a.evaluations["role"] == "rejected"                            # not novel enough to explore
    assert b.evaluations["role"] == "exploratory_parent"
    assert c.evaluations["role"] == "rejected"
    front = s.pareto()
    assert "cand_a" in front and "cand_b" in front                        # best gap vs most viable novelty
    s.state["branches"] = {x: {"active": True, "best": x, "stale": 0} for x in ("cand_a", "cand_b", "cand_c")}
    s.cfg.performance_branches, s.cfg.exploratory_branches = 1, 1
    s.assign_branch_kinds()
    kinds = {k: v["kind"] for k, v in s.state["branches"].items()}
    assert kinds["cand_a"] == "performance" and kinds["cand_c"] == "exploratory"
    assert s.patience("performance") == 2 and s.patience("exploratory") == 4


def test_topology_and_activity_aware_novelty():
    from evolution.novelty import score as novelty_score
    from migration import layer_migration as L
    from migration.weight_transfer import fresh_state
    root = tiny_spec()
    sd = fresh_state(root)
    early = L.add_loop(root, sd, ["block_0", "block_1"], 2).spec
    late = L.add_loop(root, sd, ["block_2", "block_3"], 2).spec
    # same mechanism counts, different wiring: topology tells them apart
    s_early, s_late = novelty_score(early, root, []), novelty_score(late, root, [late])
    assert s_early["feature_distance"] == s_late["feature_distance"]
    assert novelty_score(early, root, [late])["novelty_vs_archive"] > 0
    # an inactive skip connection (merge weight ~0 after training) earns no novelty
    skip = L.add_skip(root, sd, "block_0", "block_3").spec
    active = novelty_score(skip, root, [], {"merge:block_3:block_0": 0.4})
    dead = novelty_score(skip, root, [], {"merge:block_3:block_0": 0.001})
    assert active["novelty_vs_root"] > 0 and dead["novelty_vs_root"] == 0
    assert "branching/skips" not in dead["mechanisms"]


def test_tag_cap_is_enforced(tmp_path):
    from experiments.budget import BudgetError
    s = make_search(tmp_path, FakeExecutor({"L40S": 1, "H100": 1}))
    s.ledger.advance_phase("exploration")
    s.cfg.tag_caps = {"adaptive_validation": 0.05}
    s.spend_tag = "adaptive_validation"
    with pytest.raises(BudgetError):
        s.run("exploration", {"job_id": "big", "kind": "evaluate"}, 0.10)   # would exceed the cap
    s.run("exploration", {"job_id": "small", "kind": "evaluate"}, 0.04)
    assert 0 <= s.state["tag_spend"]["adaptive_validation"] <= 0.05


def test_cumulative_tracking_against_original_and_baseline(tmp_path):
    from evolution.archive import PointMetrics, PointPair
    s = make_search(tmp_path, FakeExecutor({"L40S": 1, "H100": 1}))
    s.ledger.advance_phase("exploration")
    s.state["root_flops_train"] = 30.0
    s.state["threshold"] = 0.004
    root = s.archive.get("root")
    root.inference_flops_per_token = 10.0
    root.evaluations["current"] = {"val_loss": 3.0, "retention_loss": 3.1}
    s.archive.put(root)
    c = Candidate(id="cand_x", parent_ids=["root"], spec=tiny_spec().to_dict(), fingerprint="x", status="trained",
                  tokens_trained=1000, flops_trained=30000.0, inference_flops_per_token=7.5, checkpoint="ck")
    s.archive.put(c)
    s.record_cumulative(c, "B", {"val_loss": 2.80, "retention_loss": 3.0})   # fake control stays at 3.0
    cu = c.evaluations["cumulative"]["B"]
    assert cu["vs_original"] == pytest.approx(-0.2)
    assert cu["relative_loss_change_matched_compute"] == pytest.approx(-0.2 / 3.0)
    assert cu["meets_loss_target"] is True and cu["meets_compute_target"] is True   # 25% cheaper and better
    assert cu["inference_flops_vs_original"] == pytest.approx(0.75)


def test_timeout_retry_policy():
    from experiments.progressive_evaluation import Search
    r = {"status": "failed", "error": "JobFailed: job exceeded its runtime allowance: hit its timeout of 120s"}
    assert Search.timeout_retryable(r)
    assert not Search.timeout_retryable({**r, "retried": True})
    assert not Search.timeout_retryable({"status": "failed", "error": "CUDA error"})


def test_search_benchmarks_only_listed(tmp_path):
    import json as _j
    from evaluation import benchmarks as B
    for n in ("arc_easy", "mmlu"):
        (tmp_path / f"{n}.jsonl").write_text("\n".join(_j.dumps({"q": i}) for i in range(5)))
    seen = []
    orig = B.multiple_choice_accuracy
    B.multiple_choice_accuracy = lambda m, items, enc, dev: (seen.append(len(items)), {"accuracy": 0.5})[1]
    try:
        out = B.run_suite(None, tmp_path, None, limits={"arc_easy": 2}, only_limited=True)
    finally:
        B.multiple_choice_accuracy = orig
    assert set(out) == {"arc_easy"} and seen == [2]


def test_proposal_core_ignores_prose_and_aliases():
    from experiments.progressive_evaluation import Search
    a = {"kind": "modify", "parent": "p", "ops": [{"op": "add_parallel_branch", "src": "b1", "dst": "b2",
                                                    "id": "x", "type": "mlp-only"}], "expected_benefit": "a"}
    b = {**a, "ops": [{**a["ops"][0], "type": "mlp"}], "expected_benefit": "b", "new_field": 1}
    assert Search.proposal_core(a) == Search.proposal_core(b)
    assert Search.proposal_core(a) != Search.proposal_core({**a, "parent": "q"})


def test_truncated_architect_response_keeps_complete_proposals():
    from architect.external_controller import parse_proposals
    text = ('{"observations": "x", "proposals": [{"kind": "modify", "parent": "root", "ops": '
            '[{"op": "insert_block", "after": "block_1", "id": "nb"}]}, {"kind": "new_graph", "new_spec": {"nodes": [{"id": "blo')
    ps = parse_proposals(text, "root")
    assert len(ps) == 1 and ps[0].ops[0]["op"] == "insert_block"


def test_compact_new_spec_inherits_from_parent():
    import sys
    sys.path.insert(0, "tests")
    from conftest import tiny_spec
    from architect.proposal_validator import expand_compact_spec
    p = tiny_spec()
    s = expand_compact_spec({"nodes": [{"id": "block_0"}, {"id": "m1", "type": "mlp", "like": "block_1",
                                                          "intermediate_dim": 96}, {"id": "block_3"}]}, p)
    assert s.node_ids() == ["block_0", "m1", "block_3"]
    assert s.node("m1").type == "mlp" and s.node("m1").intermediate_dim == 96
    assert s.node("block_3").hidden_dim == p.node("block_3").hidden_dim
    assert s.output.source == "block_3" and [c.from_ for c in s.connections][1] == ["block_0"]


def test_branch_behind_dead_merge_counts_as_inactive():
    import sys
    sys.path.insert(0, "tests")
    from conftest import tiny_model
    from evolution.mutation import apply_ops
    from evolution.novelty import score
    m = tiny_model()
    r = apply_ops(m.spec, m.state_dict(), [{"op": "add_parallel_branch", "src": "block_1", "dst": "block_2",
                                            "id": "br", "type": "mlp"}])
    dead = {"merge:block_2:br": 0.0, "block:br": 0.3}
    live = {"merge:block_2:br": 0.4, "block:br": 0.3}
    n_dead = score(r.spec, m.spec, [], dead)["novelty_vs_root"]
    n_live = score(r.spec, m.spec, [], live)["novelty_vs_root"]
    assert n_dead < 1e-9 < n_live


def test_new_parameters_get_a_faster_learning_rate():
    import sys
    sys.path.insert(0, "tests")
    import torch
    from conftest import tiny_model
    from training.trainer import TrainConfig, train_tokens

    class Stream:
        def batch(self, off, b, t, device):
            g = torch.Generator().manual_seed(off)
            x = torch.randint(0, 256, (b, t + 1), generator=g)
            return x[:, :-1], x[:, 1:]

    m = tiny_model()
    fast = ("blocks.block_3.mlp.down.weight",)
    before = {n: p.detach().clone() for n, p in m.named_parameters()}
    cfg = TrainConfig(batch_size=2, seq_len=16, lr=1e-4, warmup_tokens=0, new_param_lr_mult=10.0,
                      fast_params=fast)
    names = dict(m.named_parameters())
    if fast[0] not in names:
        fast = (next(n for n in names if n.endswith("weight") and names[n].dim() == 2),)
        cfg.fast_params = fast
    _, _ = train_tokens(m, Stream(), 64, 0, cfg)
    moved = {n: (p.detach() - before[n]).abs().mean().item() for n, p in m.named_parameters()}
    slow = [v for n, v in moved.items() if n not in fast and names[n].dim() == 2]
    assert moved[fast[0]] > 3 * (sum(slow) / len(slow))


def test_deploy_mismatch_is_retryable():
    from experiments.progressive_evaluation import Search
    assert Search.timeout_retryable({"status": "failed", "error":
                                     "TypeError: TrainConfig.__init__() got an unexpected keyword argument 'x'"})


def test_hypothesis_is_checked_against_telemetry_and_outcome():
    from types import SimpleNamespace
    from evolution.hypothesis import judge
    pt = lambda g: SimpleNamespace(gap=g, candidate=None, control=None)  # noqa: E731
    c = SimpleNamespace(
        id="c1", parent_ids=["p"], status="rejected",
        points={"A": pt(0.01), "B": pt(-0.004), "C": pt(None)},
        evaluations={"activity": {"merge:block_3:br": 0.2}},
        proposal={"ops": [{"op": "add_parallel_branch", "id": "br", "src": "block_2", "dst": "block_3"}],
                  "evidence": [{"node": "block_2", "metric": "util", "value": 0.41},
                               {"node": "block_5", "metric": "grad", "value": 9.0}],
                  "hypothesis": "h", "mechanism": "m", "predicted_val_loss_delta": -0.002,
                  "prediction": {"metric": "gap_B", "comparison": "<", "threshold": -0.0038,
                                 "validates_if": "v", "invalidates_if": "i"}})
    tel = {"blocks": {"block_2": {"neuron_utilisation": 0.412}, "block_5": {"grad_norm": 2.0}}}
    h = judge(c, None, tel)
    assert [e["check"] for e in h["observed"]] == ["verified", "mismatch"]
    assert h["supported"] is True and h["reasoning_supported"].startswith("partly")
    assert abs(h["gap_B_error"] - (-0.002)) < 1e-9
    c.proposal["prediction"] = {"metric": "new_mechanism_activity", "comparison": ">", "threshold": 0.05}
    assert judge(c, None, tel)["supported"] is True


def test_schema_requires_hypothesis_fields():
    import sys
    sys.path.insert(0, "tests")
    from conftest import tiny_spec
    from architect.schema import proposal_schema
    s = proposal_schema(tiny_spec(), "root", 2, [])
    req = s["properties"]["proposals"]["items"]["required"]
    assert {"evidence", "hypothesis", "mechanism", "prediction"} <= set(req)


def test_weak_prediction_is_only_partly_supported():
    from types import SimpleNamespace
    from evolution.hypothesis import judge
    pt = lambda g: SimpleNamespace(gap=g, candidate=None, control=None)  # noqa: E731
    c = SimpleNamespace(id="c", parent_ids=["p"], status="rejected",
                        points={"A": pt(0.0), "B": pt(-0.0001), "C": pt(0.0)}, evaluations={},
                        proposal={"predicted_val_loss_delta": -0.005,
                                  "prediction": {"metric": "gap_B", "comparison": "<", "threshold": 0.0038}})
    assert judge(c, None, {})["reasoning_supported"].startswith("partly")


def test_every_module_compiles():
    import pathlib
    import py_compile
    root = pathlib.Path(__file__).resolve().parents[1]
    for f in root.rglob("*.py"):
        if ".venv" not in f.parts and "runs" not in f.parts:
            py_compile.compile(str(f), doraise=True)


def test_long_error_texts_are_clipped_in_the_prompt():
    from architect.external_controller import clip
    assert len(clip("x" * 40000)) < 400


def test_new_spec_in_block_table_spelling():
    import sys
    sys.path.insert(0, "tests")
    from conftest import tiny_spec
    from architect.proposal_validator import expand_compact_spec
    p = tiny_spec()
    s = expand_compact_spec({"nodes": [
        {"id": "block_0", "type": "transformer", "hidden": 64, "mlp": 128, "heads": 4, "num_kv_heads": 2,
         "inputs": "embedding"},
        {"id": "m", "type": "mlp", "hidden": 64, "mlp": 96, "inputs": "block_0"},
        {"id": "block_3", "type": "transformer", "hidden": 64, "mlp": 128, "heads": 4, "num_kv_heads": 2}],
        "connections": [{"src": "m", "dst": "block_3"}, {"src": "block_0", "dst": "block_3"}]}, p)
    assert s.node("m").intermediate_dim == 96 and s.node("block_0").num_heads == 4
    c = s.inputs_of("block_3")
    assert c.from_ == ["m", "block_0"] and c.merge == "weighted" and c.init_weights == [1.0, 0.0]


def test_new_spec_nodes_without_inputs_follow_the_chain():
    import sys
    sys.path.insert(0, "tests")
    from conftest import tiny_spec
    from architect.proposal_validator import expand_compact_spec
    s = expand_compact_spec({"nodes": [{"id": "block_0"}, {"id": "block_1"}, {"id": "block_2"}],
                             "connections": [{"src": "block_0", "dst": "block_2"}]}, tiny_spec())
    assert s.inputs_of("block_0").from_ == ["embedding"] and s.inputs_of("block_1").from_ == ["block_0"]
    assert s.inputs_of("block_2").from_ == ["block_0"]
