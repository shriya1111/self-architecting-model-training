"""Verification items 13, 15, 16 and the search components."""
import json
import random
import sqlite3

import pytest
import yaml

from architect.external_controller import ScriptedArchitect, parse_proposals
from architect.proposal_validator import Proposal, validate_proposal
from evolution.archive import Archive, Candidate, PointMetrics, PointPair
from evolution.crossover import CrossoverError, crossover
from evolution.lineage import lineage_totals, novelty
from evolution.mutation import OpError, apply_ops
from evolution.parent_selection import score_parents, select_parent
from migration import layer_migration as L
from migration import width_migration as W
from model.graph_validator import ResourceLimits
from tests.conftest import logits_of, tiny_model, tiny_spec
from visualization.lineage_viz import STAMP, render

LIM = ResourceLimits(max_params=10**9, max_iterations=4, dim_multiple=16, seq_len=64)


def _cand(cid, parents, spec, status="trained", gap_b=None, branch="b0", tokens=100, ckpt="x"):
    c = Candidate(id=cid, parent_ids=parents, spec=spec.to_dict(), fingerprint=spec.fingerprint(),
                  status=status, branch=branch, tokens_trained=tokens, flops_trained=tokens * 10.0,
                  cost=0.01 * tokens, checkpoint=ckpt)
    if gap_b is not None:
        c.points["B"] = PointPair(candidate=PointMetrics(val_loss=3.0 + gap_b), control=PointMetrics(val_loss=3.0),
                                  status="measured")
    return c


def test_archive_persistence_and_tamper_detection(tmp_path):
    a = Archive(tmp_path / "arch.jsonl")
    s = tiny_spec()
    a.put(_cand("root", [], s, status="root", branch=None))
    a.put(_cand("c1", ["root"], s, gap_b=-0.01))
    c = a.get("c1")
    c.status = "promoted"
    a.put(c)
    b = Archive(tmp_path / "arch.jsonl")
    assert [x.id for x in b.all()] == ["root", "c1"] and b.get("c1").status == "promoted"
    assert b.verify()
    lines = (tmp_path / "arch.jsonl").read_text().splitlines()
    rec = json.loads(lines[1])
    rec["candidate"]["status"] = "selected"  # tamper with history
    lines[1] = json.dumps(rec, sort_keys=True)
    (tmp_path / "arch.jsonl").write_text("\n".join(lines) + "\n")
    assert not Archive(tmp_path / "arch.jsonl").verify()


def test_lineage_totals_and_crossover_parents(tmp_path):
    a = Archive(tmp_path / "a.jsonl")
    s = tiny_spec()
    a.put(_cand("root", [], s, status="root", tokens=0))
    a.put(_cand("c1", ["root"], s, tokens=100))
    a.put(_cand("c2", ["c1"], s, tokens=50))
    a.put(_cand("c3", ["root"], s, tokens=70))
    a.put(_cand("x", ["c2", "c3"], s, tokens=10))
    t = lineage_totals(a, "x")
    assert t["tokens"] == 230 and set(t["candidates"]) == {"root", "c1", "c2", "c3", "x"}


def test_parent_selection_deterministic_and_penalises_children(tmp_path):
    a = Archive(tmp_path / "a.jsonl")
    s = tiny_spec()
    a.put(_cand("root", [], s, status="root", branch=None))
    a.put(_cand("good", ["root"], s, gap_b=-0.05))
    a.put(_cand("bad", ["root"], s, gap_b=+0.05))
    a.put(_cand("gone", ["root"], s, gap_b=-0.5, ckpt=None))  # no checkpoint: not selectable
    picks1 = [select_parent(a, random.Random(3), active_branches=["b0"]).id for _ in range(20)]
    picks2 = [select_parent(a, random.Random(3), active_branches=["b0"]).id for _ in range(20)]
    assert picks1 == picks2 and "gone" not in picks1
    before = {p.id: p.prob for p in score_parents(a, active_branches=["b0"])}
    assert before["good"] > before["bad"]
    for i in range(3):
        a.put(_cand(f"kid{i}", ["good"], s, gap_b=0.0, branch="other"))
    after = {p.id: p.prob for p in score_parents(a, active_branches=["b0"])}
    assert after["good"] < before["good"]


def test_novelty_and_proposal_validation(tmp_path):
    a = Archive(tmp_path / "a.jsonl")
    m = tiny_model()
    a.put(_cand("root", [], m.spec, status="root", branch=None))
    assert novelty(m.spec, a)[0] == 0.0
    ok = validate_proposal(Proposal(kind="modify", parent="root",
                                    ops=[{"op": "set_mlp_width", "node": "block_1", "width": 192}]), a, LIM)
    assert ok.ok and ok.migration_label == "exact"
    dup = validate_proposal(Proposal(kind="modify", parent="root",
                                     ops=[{"op": "set_mlp_width", "node": "block_1", "width": 128}]), a, LIM)
    assert not dup.ok and "not novel" in dup.reason
    bad = validate_proposal(Proposal(kind="modify", parent="root",
                                     ops=[{"op": "add_loop", "blocks": ["block_1"], "iterations": 9}]), a, LIM)
    assert not bad.ok
    unknown = validate_proposal(Proposal(kind="modify", parent="root", ops=[{"op": "rewrite_activation"}]), a, LIM)
    assert not unknown.ok and "unknown operation" in unknown.reason
    big = validate_proposal(Proposal(kind="modify", parent="root",
                                     ops=[{"op": "set_mlp_width", "node": "block_1", "width": 4096}]), a,
                            ResourceLimits(max_params=200_000, dim_multiple=16))
    assert not big.ok and "exceeds" in big.reason


def test_ops_compose_and_reject_bad_fields(ids):
    m = tiny_model()
    sd = m.state_dict()
    r = apply_ops(m.spec, sd, [{"op": "insert_block", "after": "block_1", "id": "nb"},
                              {"op": "set_mlp_width", "node": "block_2", "width": 192, "method": "zero"},
                              {"op": "add_skip", "src": "block_0", "dst": "block_3"}])
    assert r.label == "exact"
    import torch
    assert torch.allclose(logits_of(m.spec, sd, ids), logits_of(r.spec, r.state_dict, ids), atol=1e-5)
    with pytest.raises(OpError):
        apply_ops(m.spec, sd, [{"op": "insert_block", "after": "block_1"}])  # missing id


def test_crossover_compatible_and_incompatible(ids):
    m = tiny_model()
    sd = m.state_dict()
    a = W.widen_mlp(m.spec, sd, "block_1", 192)
    b = W.change_hidden_dim(m.spec, sd, ["block_2"], 96)
    child = crossover(a.spec, a.state_dict, b.spec, b.state_dict, ["block_2"])
    assert child.label in ("approximate", "retrain")
    assert child.spec.node("block_1").intermediate_dim == 192 and child.spec.node("block_2").hidden_dim == 96
    logits_of(child.spec, child.state_dict, ids)
    c = L.insert_block(m.spec, sd, "block_0", "only_in_c")
    with pytest.raises(CrossoverError):
        crossover(a.spec, a.state_dict, c.spec, c.state_dict, ["only_in_c"])


def test_parse_proposals_and_scripted_architect():
    text = '{"proposals": [{"kind": "modify", "ops": [{"op": "add_skip", "src": "block_0", "dst": "block_2"}], ' \
           '"estimated_compute": {"flops": "+0%"}}, {"kind": "no_change"}, {"kind": "weird"}]}'
    ps = parse_proposals(text, "root")
    assert ps[0].kind == "modify" and ps[0].parent == "root" and ps[1].kind == "no_change"
    assert ps[2].ops == [] and "unparseable" in ps[2].risks  # malformed -> rejected at T0 later
    sa = ScriptedArchitect([[{"kind": "no_change"}]])
    parent = _cand("root", [], tiny_spec(), status="root", branch=None)
    out = sa.propose(parent, None, {}, {}, 1)
    assert out[0].kind == "no_change" and out[0].parent == "root"


# ------------------------------------------------------------------ smoke
@pytest.fixture(scope="module")
def smoke_run(tmp_path_factory):
    from run_search import build, main, report
    d = tmp_path_factory.mktemp("smoke")
    cfg = yaml.safe_load(open("configs/smoke.yaml"))
    cfg["workdir"] = str(d / "run")
    cfg["runner"]["data_dir"] = str(d / "data")
    p = d / "smoke.yaml"
    p.write_text(yaml.safe_dump(cfg))
    main(["--config", str(p), "--stage", "all"])
    _, s = build(str(p))
    return s


def test_smoke_end_to_end(smoke_run):
    s = smoke_run
    assert s.archive.verify()
    st = s.state
    assert st["winner"] is not None and "final" in st
    for k in ("original_qwen", "fixed_architecture_baseline", "evolved_consolidated"):
        assert st["final"][k]["test_loss"] > 0
    rep = s.ledger.report()
    assert rep["spent"] <= 150 and rep["phase"] == "final"
    assert (s.dir / "lineage.html").exists() and (s.dir / "intervention_dataset.jsonl").exists()
    recs = [json.loads(l) for l in (s.dir / "intervention_dataset.jsonl").read_text().splitlines()]
    assert any(r["status"] in ("rejected", "rejected_t0") for r in recs)  # failures are retained


def test_points_abc_paired_with_controls(smoke_run):
    trained = [c for c in smoke_run.archive.all() if c.tier in ("T1", "T2", "T3") and c.status != "failed"]
    assert trained
    for c in trained:
        for p in ("A", "B"):
            assert c.points[p].status == "measured" and c.points[p].candidate and c.points[p].control
        pc = c.points["C"]
        assert (pc.status == "measured" and pc.control is not None) or \
               (pc.status == "not_reached" and pc.reason)


def test_cached_control_reused(smoke_run):
    s = smoke_run
    con = sqlite3.connect(s.ledger.path)
    jobs = [r[0] for r in con.execute("SELECT job FROM reservations WHERE job LIKE 'ctl_root/%'")]
    root_children = [c for c in s.archive.all() if c.parent_ids[:1] == ["root"] and c.tier != "T0"]
    assert len(root_children) >= 2
    # the control is trained once per horizon and shared by all children of the root; extra
    # segments only appear for compute-matched comparisons of candidates with a different FLOP cost
    assert len(jobs) == len(set(jobs))
    t1 = s.cfg.t1_tokens
    assert sum(1 for j in jobs if j == f"ctl_root/to_{t1}") == 1


def test_visualization_stamp(smoke_run, tmp_path):
    html = (smoke_run.dir / "lineage.html").read_text()
    assert STAMP in html
    # measured runs: no stamp, run ids shown
    a = smoke_run.archive
    for c in a.all():
        for pp in c.points.values():
            for m in (pp.candidate, pp.control):
                if m is not None:
                    m.source = "measured"
    out = render(a, tmp_path / "measured.html")
    text = out.read_text()
    assert STAMP not in text and "runs:" in text


def test_modal_architect_bills_ledger_and_parses(tmp_path):
    """The Modal-hosted architect is billed by wall time to the architect pot (fake backend, no network)."""
    from architect.external_controller import ModalArchitect
    from experiments.budget import Ledger
    led = Ledger(tmp_path / "l.sqlite")
    led.init_pots()
    seen = {}

    def fake_backend(messages, temperature, max_tokens):
        seen["messages"] = messages
        return ('<think>reasoning</think>```json\n{"proposals": [{"kind": "modify", "ops": '
                '[{"op": "add_skip", "src": "block_0", "dst": "block_2"}], "predicted_val_loss_delta": -0.01}]}\n```')

    arch = ModalArchitect(led, model="Qwen/Qwen3-14B", gpu_per_hour=2.0, max_cost_per_call=0.3, backend=fake_backend)
    a = Archive(tmp_path / "a.jsonl")
    parent = _cand("root", [], tiny_spec(), status="root", branch=None)
    a.put(parent)
    props = arch.propose(parent, a, {}, {"lessons": []}, 1)
    assert props[0].kind == "modify" and props[0].ops[0]["op"] == "add_skip"
    assert "operations" in seen["messages"][1]["content"]
    rep = led.report()["pots"]["architect_api"]
    assert rep["reserved"] == 0 and 0 <= rep["spent"] < 0.3


def test_t0_classification():
    from evolution.t0_analysis import classify
    assert classify("not novel: duplicates cand_014")["class"] == "duplicate"
    assert classify("SpecError: connection graph contains a cycle (use `recurrence` for loops)")["class"] == "unsupported"
    assert classify("SpecError: loop chain broken: block_14 must take exactly [block_13] as input")["class"] == "unsupported"
    assert classify("SpecError: nodes do not contribute to the output: ['x']")["class"] == "mathematically_invalid"
    assert classify("OpError: unknown operation 'grow'; allowed: []")["class"] == "formatting_error"
    assert classify("SpecError: parameter count 9 exceeds limit 8")["class"] == "resource_limit"
    assert classify("ValueError: 'block_99' is not a node with inputs")["class"] == "incorrectly_specified"
    assert not classify("not novel")["architectural"] and classify("causality violated")["architectural"]


def test_repairs_keep_the_mechanism():
    import sys
    sys.path.insert(0, "tests")
    from conftest import tiny_model
    from evolution.mutation import apply_ops
    from evolution.t0_analysis import repair
    m = tiny_model(num_layers=6)
    spec, sd = m.spec, m.state_dict()
    # cand_023: a branch from a block back into itself -> self-feedback
    ops = [{"op": "add_parallel_branch", "src": "block_3", "dst": "block_3", "id": "b3a", "type": "mlp",
            "intermediate_dim": 64}]
    fixed, notes = repair(ops, spec, "SpecError: connection graph contains a cycle")
    assert fixed[0]["op"] == "add_feedback" and fixed[0]["node"] == "block_3" and notes
    assert apply_ops(spec, sd, fixed).spec.feedback_of("block_3").via == "b3a"
    # cand_008: branch into a block removed by the same proposal -> its successor
    ops = [{"op": "remove_block", "node": "block_3"},
           {"op": "add_parallel_branch", "src": "block_2", "dst": "block_3", "id": "x", "type": "mlp"}]
    fixed, _ = repair(ops, spec, "ValueError: 'block_3' is not a node with inputs")
    assert fixed[1]["dst"] == "block_4"
    apply_ops(spec, sd, fixed)
    # cand_007: one width change across blocks of different widths -> one change per uniform run
    r = apply_ops(spec, sd, [{"op": "set_hidden_dim", "nodes": ["block_2", "block_3"], "dim": 96}])
    ops = [{"op": "set_hidden_dim", "nodes": ["block_1", "block_2", "block_3", "block_4"], "dim": 128}]
    fixed, _ = repair(ops, r.spec, "OpError: all nodes in a region must currently share one hidden_dim")
    assert [o["nodes"] for o in fixed] == [["block_1"], ["block_2", "block_3"], ["block_4"]]
    out = apply_ops(r.spec, r.state_dict, fixed).spec
    assert all(out.node(f"block_{i}").hidden_dim == 128 for i in range(1, 5))


def test_loop_repair_fills_the_region_between_named_blocks():
    import sys
    sys.path.insert(0, "tests")
    from conftest import tiny_model
    from evolution.mutation import apply_ops
    from evolution.t0_analysis import repair
    m = tiny_model(num_layers=6)
    r = apply_ops(m.spec, m.state_dict(), [{"op": "insert_block", "after": "block_2", "id": "block_2b"}])
    ops = [{"op": "add_loop", "blocks": ["block_2", "block_3"], "iterations": 2}]
    fixed, _ = repair(ops, r.spec, "SpecError: loop chain broken: block_3 must take exactly [block_2] as input")
    assert fixed[0]["blocks"] == ["block_2", "block_2b", "block_3"]
    apply_ops(r.spec, r.state_dict, fixed)
