"""Verification items 1, 5, 6, 7, 8, 10 (graph engine)."""
import os

import pytest
import torch

from model.architecture_spec import ArchitectureSpec, RecurrenceSpec
from model.graph_model import GraphModel, build_model
from model.graph_validator import ResourceLimits, SpecError, estimate, validate
from model.primitives.core import KVCache
from model.qwen_import import convert_state_dict, spec_from_hf_config
from tests.conftest import tiny_model, tiny_spec


def test_reconstruct_tiny_qwen_matches_transformers(ids):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, tie_word_embeddings=True)
    ref = Qwen3ForCausalLM(cfg).eval()
    m = build_model(spec_from_hf_config(cfg.to_dict()), convert_state_dict(ref.state_dict())).eval()
    with torch.no_grad():
        assert torch.allclose(ref(ids).logits, m(ids), atol=1e-5)


@pytest.mark.skipif(not os.environ.get("RUN_QWEN"), reason="set RUN_QWEN=1 to load the real 0.6B checkpoint")
def test_reconstruct_real_qwen3_0_6b():
    from transformers import AutoModelForCausalLM
    from model.qwen_import import load_qwen
    spec, sd, _ = load_qwen("Qwen/Qwen3-0.6B-Base")
    m = build_model(spec, sd).eval()
    ref = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B-Base", dtype=torch.float32).eval()
    x = torch.randint(0, 150000, (1, 32))
    with torch.no_grad():
        assert (ref(x).logits - m(x)).abs().max() < 1e-4
    assert m.num_params() == estimate(spec).params


def test_param_estimate_matches_model(tiny):
    assert tiny.num_params() == tiny.estimate.params


def test_causality(tiny, ids):
    with torch.no_grad():
        a = tiny(ids)
        ids2 = ids.clone()
        ids2[:, 12:] = (ids2[:, 12:] + 7) % 256
        b = tiny(ids2)
    assert torch.allclose(a[:, :12], b[:, :12], atol=1e-6)
    assert not torch.allclose(a[:, 12:], b[:, 12:])


def _loop_spec(share=True, reinject=False, iters=3):
    s = tiny_spec()
    s.recurrence.append(RecurrenceSpec(blocks=["block_1", "block_2"], iterations=iters,
                                       share_weights=share, reinject_input=reinject))
    return s


@pytest.mark.parametrize("share,reinject", [(True, False), (True, True), (False, False)])
def test_loop_forward_backward_and_cache(share, reinject, ids):
    torch.manual_seed(0)
    m = GraphModel(_loop_spec(share, reinject))
    if reinject:
        with torch.no_grad():
            m.reinject["loop_block_1"].fill_(0.5)
    out = m(ids)
    out.float().pow(2).mean().backward()
    for n, p in m.named_parameters():
        assert p.grad is not None, n
    # causality and KV-cache correctness inside loops
    m.eval()
    with torch.no_grad():
        full = m(ids[:1])
        cache = KVCache()
        pre = m(ids[:1, :10], cache)
        step = torch.cat([m(ids[:1, i:i + 1], cache) for i in range(10, 24)], 1)
    assert torch.allclose(full[:, :10], pre, atol=1e-5)
    assert torch.allclose(full[:, 10:], step, atol=1e-5)
    g1 = m.generate(ids[:1, :6], 6, use_cache=True)
    g2 = m.generate(ids[:1, :6], 6, use_cache=False)
    assert torch.equal(g1, g2)


def test_shared_weight_gradient_is_sum_over_iterations(ids):
    """Gradient of a weight shared across loop iterations == sum of per-iteration gradients."""
    torch.manual_seed(0)
    shared = GraphModel(_loop_spec(share=True, iters=3))
    unshared = GraphModel(_loop_spec(share=False, iters=3))
    sd = dict(shared.state_dict())
    for k, v in shared.state_dict().items():
        for b in ("block_1", "block_2"):
            if k.startswith(f"blocks.{b}."):
                for it in (1, 2):
                    sd[f"blocks.{b}__it{it}." + k[len(f'blocks.{b}.'):]] = v
    unshared.load_state_dict(sd)
    x = ids[:1]
    shared(x).float().pow(2).mean().backward()
    unshared(x).float().pow(2).mean().backward()
    for name in ("attn.q_proj.weight", "mlp.down_proj.weight"):
        g_shared = dict(shared.named_parameters())[f"blocks.block_1.{name}"].grad
        un = dict(unshared.named_parameters())
        g_sum = sum(un[k].grad for k in (f"blocks.block_1.{name}", f"blocks.block_1__it1.{name}",
                                          f"blocks.block_1__it2.{name}"))
        assert torch.allclose(g_shared, g_sum, atol=1e-6)


def test_share_with_gradients_accumulate(ids):
    s = tiny_spec()
    s.node("block_3").share_with = "block_1"
    m = GraphModel(s)
    assert "block_3" not in m.blocks
    m(ids).float().mean().backward()
    assert m.blocks["block_1"].attn.q_proj.weight.grad is not None


def test_serialization_roundtrip(tmp_path, ids):
    m = tiny_model()
    s = _loop_spec()
    m2 = GraphModel(s)
    m2.load_state_dict(m.state_dict())
    s.save(tmp_path / "a.yaml")
    torch.save(m2.state_dict(), tmp_path / "w.pt")
    s2 = ArchitectureSpec.load(tmp_path / "a.yaml")
    assert s2.fingerprint() == s.fingerprint()
    m3 = build_model(s2, torch.load(tmp_path / "w.pt"))
    m2.eval(); m3.eval()
    with torch.no_grad():
        assert torch.equal(m2(ids), m3(ids))


def test_validator_rejections():
    lim = ResourceLimits(max_iterations=4, dim_multiple=16)
    s = tiny_spec()
    s.connections.append(s.connections[1].model_copy())  # duplicate incoming spec
    with pytest.raises(SpecError):
        validate(s, lim)
    s = tiny_spec()
    s.connections[0].from_ = ["block_3"]  # cycle
    with pytest.raises(SpecError):
        validate(s, lim)
    with pytest.raises(Exception):  # unbounded: pydantic hard cap
        RecurrenceSpec(blocks=["block_1"], iterations=1000)
    s = _loop_spec(iters=6)
    with pytest.raises(SpecError):
        validate(s, lim)
    s = tiny_spec()
    s.node("block_2").hidden_dim = 72  # incompatible shape: not multiple of 16
    with pytest.raises(SpecError):
        validate(s, lim)
    s = tiny_spec()
    s.node("block_2").num_kv_heads = 3
    with pytest.raises(SpecError):
        validate(s, lim)
    s = tiny_spec()
    with pytest.raises(SpecError):
        validate(s, ResourceLimits(max_params=1000))
    s = tiny_spec()
    s.output.source = "block_2"  # block_3 becomes dead compute
    with pytest.raises(SpecError):
        validate(s, lim)


def test_flops_count_loops():
    base = estimate(tiny_spec(), seq_len=128)
    loop = estimate(_loop_spec(iters=3), seq_len=128)
    assert loop.params == base.params
    assert loop.flops_per_token_fwd > base.flops_per_token_fwd
    assert loop.effective_depth == base.effective_depth + 4


def test_adaptive_loop_halting_cache_and_gradients(ids):
    """Adaptive recurrence: near-identical to the fixed loop at insertion, causal, KV-cache safe,
    trainable halting, and a ponder cost that is exposed for the trainer."""
    from migration import layer_migration as L
    m = tiny_model()
    sd = m.state_dict()
    fixed = L.add_loop(m.spec, sd, ["block_1", "block_2"], 3)
    ada = L.make_loop_adaptive(fixed.spec, fixed.state_dict, "block_1")
    mf, ma = GraphModel(fixed.spec), GraphModel(ada.spec)
    mf.load_state_dict(fixed.state_dict); ma.load_state_dict(ada.state_dict)
    mf.eval(); ma.eval()
    with torch.no_grad():
        assert (mf(ids) - ma(ids)).abs().max() < 1e-3          # starts as the fixed loop
    assert ma.num_params() == estimate(ada.spec).params
    # make halting active, then check causality, cache equivalence and gradients
    with torch.no_grad():
        unit = ma.halting["loop_block_1"]
        unit.weight.normal_(0, 0.05); unit.bias.fill_(0.0)
        a = ma(ids); ids2 = ids.clone(); ids2[:, 12:] = (ids2[:, 12:] + 5) % 256
        b = ma(ids2)
    assert torch.allclose(a[:, :12], b[:, :12], atol=1e-5)
    assert 1.0 <= ma.last_ponder["loop_block_1"] <= 3.0
    with torch.no_grad():
        full = ma(ids[:1]); cache = KVCache()
        pre = ma(ids[:1, :10], cache)
        step = torch.cat([ma(ids[:1, i:i + 1], cache) for i in range(10, 24)], 1)
    assert torch.allclose(full[:, 10:], step, atol=1e-4)
    ma.train()
    out = ma(ids)
    loss = out.float().pow(2).mean() + ma.aux_loss
    loss.backward()
    assert ma.halting["loop_block_1"].weight.grad is not None and ma.aux_loss.item() > 0


def test_self_feedback_exact_causal_cached_and_trainable(tiny):
    import torch
    from evolution.mutation import apply_ops
    from model.graph_model import GraphModel
    sd = tiny.state_dict()
    ids = torch.randint(0, 256, (2, 12))
    base = tiny(ids)
    for ops in ([{"op": "add_feedback", "node": "block_1", "id": "fb1", "type": "mlp", "iterations": 3}],
                [{"op": "add_loop", "blocks": ["block_1", "block_2"], "iterations": 2},
                 {"op": "add_feedback", "node": "block_2", "id": "fb2", "type": "transformer"}]):
        r = apply_ops(tiny.spec, sd, ops)
        m = GraphModel(r.spec)
        m.load_state_dict(r.state_dict)
        m.eval()
        if len(ops) == 1:   # exact at insertion (g starts at zero)
            assert r.label == "exact"
            assert torch.allclose(m(ids), base, atol=1e-5)
        # make g non-trivial, then check causality and the KV cache
        with torch.no_grad():
            for n, p in m.named_parameters():
                if n.startswith(f"blocks.{ops[-1]['id']}.") and p.dim() == 2:
                    p.normal_(0, 0.05)
        full = m(ids)
        ids2 = ids.clone(); ids2[:, 8:] = (ids2[:, 8:] + 1) % 256
        assert torch.allclose(m(ids2)[:, :8], full[:, :8], atol=1e-5)
        from model.primitives.core import KVCache
        cache = KVCache()
        a = m(ids[:, :7], cache)
        b = m(ids[:, 7:], cache)
        assert torch.allclose(torch.cat([a, b], 1), full, atol=1e-4)
        m.train()
        m(ids).sum().backward()
        g = [p.grad for n, p in m.named_parameters() if n.startswith(f"blocks.{ops[-1]['id']}.")]
        assert any(x is not None and x.abs().sum() > 0 for x in g)
        est = r.spec and __import__("model.graph_validator", fromlist=["estimate"]).estimate(r.spec)
        assert est.flops_per_token_fwd > __import__("model.graph_validator", fromlist=["estimate"]).estimate(tiny.spec).flops_per_token_fwd


def test_chained_weight_sharing_resolves_to_one_owner(tiny):
    from evolution.mutation import apply_ops
    r = apply_ops(tiny.spec, tiny.state_dict(),
                  [{"op": "share_weights", "node": "block_0", "target": "block_1"},
                   {"op": "share_weights", "node": "block_1", "target": "block_2"},
                   {"op": "share_weights", "node": "block_2", "target": "block_3"}])
    assert [r.spec.node(f"block_{i}").share_with for i in range(4)] == ["block_3"] * 3 + [None]


def test_feedback_on_a_block_inside_an_existing_loop(tiny):
    from evolution.mutation import apply_ops
    r = apply_ops(tiny.spec, tiny.state_dict(), [{"op": "add_loop", "blocks": ["block_1", "block_2"], "iterations": 2}])
    r2 = apply_ops(r.spec, r.state_dict, [{"op": "add_feedback", "node": "block_1", "id": "fb"}])
    assert r2.spec.feedback_of("block_1").via == "fb"


def test_branch_from_outside_into_a_looped_block(tiny):
    import torch
    from evolution.mutation import apply_ops
    from model.graph_model import GraphModel
    r = apply_ops(tiny.spec, tiny.state_dict(), [{"op": "add_loop", "blocks": ["block_1", "block_2"], "iterations": 2}])
    r2 = apply_ops(r.spec, r.state_dict, [{"op": "add_parallel_branch", "src": "block_0", "dst": "block_2",
                                           "id": "side", "type": "mlp"}])
    m1, m2 = GraphModel(r.spec), GraphModel(r2.spec)
    m1.load_state_dict(r.state_dict); m2.load_state_dict(r2.state_dict)
    ids = torch.randint(0, 256, (2, 10))
    assert torch.allclose(m1.eval()(ids), m2.eval()(ids), atol=1e-5)   # zero-weight branch: exact
    import pytest
    from model.graph_validator import SpecError
    with pytest.raises(Exception):
        apply_ops(r.spec, r.state_dict, [{"op": "add_parallel_branch", "src": "block_1", "dst": "block_2",
                                          "id": "inside", "type": "mlp"}])
