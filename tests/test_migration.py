"""Verification items 2, 3, 4, 9 (weight migration and optimizer state)."""
import pytest
import torch

from migration import layer_migration as L
from migration import width_migration as W
from migration.optimizer_transfer import (load_named_optimizer_state, named_optimizer_state,
                                          transfer_optimizer_state)
from migration.weight_transfer import generic_transfer
from model.graph_model import GraphModel
from model.graph_validator import validate, ResourceLimits
from tests.conftest import logits_of, tiny_model

LOOSE = ResourceLimits(max_iterations=8, dim_multiple=1)


@pytest.fixture
def base(tiny):
    return tiny.spec, {k: v.clone() for k, v in tiny.state_dict().items()}


def same(spec_a, sd_a, spec_b, sd_b, ids, atol=1e-5):
    return torch.allclose(logits_of(spec_a, sd_a, ids), logits_of(spec_b, sd_b, ids), atol=atol)


@pytest.mark.parametrize("method", ["duplicate", "zero"])
def test_mlp_expansion_is_function_preserving(base, ids, method):
    spec, sd = base
    r = W.widen_mlp(spec, sd, "block_1", 192, method=method)
    assert r.label == "exact" and r.spec.node("block_1").intermediate_dim == 192
    assert same(spec, sd, r.spec, r.state_dict, ids)


def test_mlp_duplicate_many_copies(base, ids):
    spec, sd = base
    r = W.widen_mlp(spec, sd, "block_2", 384, method="duplicate")  # more copies than neurons
    assert same(spec, sd, r.spec, r.state_dict, ids)


def test_mlp_shrink_and_redistribute(base, ids):
    spec, sd = base
    r = W.redistribute_mlp(spec, sd, {"block_0": 64, "block_3": 192})
    assert r.label == "approximate"
    validate(r.spec, LOOSE)
    logits_of(r.spec, r.state_dict, ids)


def test_identity_layer_insertion(base, ids):
    spec, sd = base
    for t in ("transformer", "attention", "mlp"):
        r = L.insert_block(spec, sd, "block_1", f"new_{t}", t)
        assert r.label == "exact"
        assert same(spec, sd, r.spec, r.state_dict, ids)
    r = L.insert_block(spec, sd, "embedding", "first")
    assert same(spec, sd, r.spec, r.state_dict, ids)
    r = L.insert_block(spec, sd, "block_3", "last")
    assert r.spec.output.source == "last" and same(spec, sd, r.spec, r.state_dict, ids)


def test_hidden_dim_expansion_projections(base, ids):
    spec, sd = base
    r = W.change_hidden_dim(spec, sd, ["block_1", "block_2"], 96)
    assert r.label == "exact"
    m = GraphModel(r.spec)
    assert any(k.endswith("__to__block_1") for k in m.edges)
    # exact up to the RMSNorm epsilon
    assert same(spec, sd, r.spec, r.state_dict, ids, atol=1e-4)
    # region that includes the output (tied embeddings -> out_proj, FIX 7)
    r2 = W.change_hidden_dim(spec, sd, ["block_2", "block_3"], 128)
    assert "out_proj.proj.weight" in r2.state_dict
    assert same(spec, sd, r2.spec, r2.state_dict, ids, atol=1e-4)
    # widening the neighbours too: boundaries become identity or explicit square projections
    r3 = W.change_hidden_dim(r.spec, r.state_dict, ["block_0", "block_3"], 96)
    assert "edges.block_0__to__block_1.proj.weight" not in r3.state_dict
    assert r3.spec.inputs_of("block_3").projection
    assert same(spec, sd, r3.spec, r3.state_dict, ids, atol=1e-4)


def test_hidden_dim_compression_runs(base, ids):
    spec, sd = base
    r = W.change_hidden_dim(spec, sd, ["block_1", "block_2"], 48)
    assert r.label == "approximate"
    out = logits_of(r.spec, r.state_dict, ids)
    assert torch.isfinite(out).all()


def test_loops_sharing_and_connectivity(base, ids):
    spec, sd = base
    r = L.add_loop(spec, sd, ["block_1", "block_2"], 1)
    assert r.label == "exact" and same(spec, sd, r.spec, r.state_dict, ids)
    r = L.add_loop(spec, sd, ["block_1", "block_2"], 2, reinject_input=True)
    assert r.label == "approximate"
    logits_of(r.spec, r.state_dict, ids)
    r2 = L.set_loop_iterations(r.spec, r.state_dict, "block_1", 3)
    assert r2.spec.recurrence[0].iterations == 3
    r = L.add_loop(spec, sd, ["block_2"], 3, share_weights=False)
    assert "blocks.block_2__it2.attn.q_proj.weight" in r.state_dict
    r = L.share_weights(spec, sd, "block_3", "block_2")
    assert not any(k.startswith("blocks.block_3.") for k in r.state_dict)
    back = L.unshare_weights(r.spec, r.state_dict, "block_3")
    assert torch.equal(back.state_dict["blocks.block_3.attn.q_proj.weight"],
                       sd["blocks.block_2.attn.q_proj.weight"])
    r = L.add_skip(spec, sd, "block_0", "block_3")
    assert same(spec, sd, r.spec, r.state_dict, ids)
    back = L.remove_input(r.spec, r.state_dict, "block_3", "block_0")
    assert back.label == "exact" and same(spec, sd, back.spec, back.state_dict, ids)
    r = L.add_parallel_branch(spec, sd, "block_0", "block_2", "branch", "mlp")
    assert same(spec, sd, r.spec, r.state_dict, ids)
    r = L.add_parallel_branch(spec, sd, "block_0", "block_2", "wide_branch", "transformer", hidden_dim=128)
    assert same(spec, sd, r.spec, r.state_dict, ids)


def test_remove_duplicate_swap(base, ids):
    spec, sd = base
    r = L.remove_block(spec, sd, "block_2")
    assert "block_2" not in r.spec.node_ids()
    logits_of(r.spec, r.state_dict, ids)
    r = L.duplicate_block(spec, sd, "block_1", "block_1b")
    assert torch.equal(r.state_dict["blocks.block_1b.mlp.up_proj.weight"], sd["blocks.block_1.mlp.up_proj.weight"])
    r = L.swap_adjacent(spec, sd, "block_1", "block_2")
    assert r.spec.node_ids().index("block_2") < r.spec.node_ids().index("block_1")
    logits_of(r.spec, r.state_dict, ids)


def test_untie_embeddings(base, ids):
    spec, sd = base
    r = L.untie_embeddings(spec, sd)
    assert not r.spec.output.tie_embeddings and same(spec, sd, r.spec, r.state_dict, ids)


def test_generic_transfer_for_new_graph(base, ids):
    spec, sd = base
    new = L.insert_block(spec, sd, "block_1", "x").spec
    new.node("block_3").intermediate_dim = 192
    r = generic_transfer(spec, sd, new)
    assert r.label == "approximate" and r.stats["transferred_fraction"] > 0.6
    logits_of(r.spec, r.state_dict, ids)


def test_optimizer_state_migration(ids):
    m = tiny_model()
    m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    for _ in range(2):
        opt.zero_grad()
        m(ids).float().pow(2).mean().backward()
        opt.step()
    old = named_optimizer_state(m, opt)
    r = W.shrink_mlp(m.spec, m.state_dict(), "block_1", 64)
    r = r.then(W.widen_mlp(r.spec, r.state_dict, "block_1", 96, method="zero"))
    new_named, rep = transfer_optimizer_state(old, r.state_dict, r.index_maps)
    assert rep["reindexed"] == 3 and rep["kept"] > 0
    k = "blocks.block_1.mlp.up_proj.weight"
    keep = r.index_maps[k][0]
    for j, i in enumerate(keep):
        if i >= 0:
            assert torch.equal(new_named[k]["exp_avg"][j], old[k]["exp_avg"][i])
        else:
            assert new_named[k]["exp_avg"][j].abs().sum() == 0
    m2 = GraphModel(r.spec)
    m2.load_state_dict(r.state_dict)
    opt2 = torch.optim.AdamW(m2.parameters(), lr=1e-3)
    assert load_named_optimizer_state(m2, opt2, new_named) == len(new_named)
    m2(ids).float().mean().backward()
    opt2.step()  # runs with migrated state
