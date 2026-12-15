import pytest
import torch

from evolution.mutation import apply_op
from model.architecture_spec import sequential_spec, ArchitectureSpec
from model.graph_model import GraphModel
from model.graph_validator import SpecError, estimate
from phase2 import checked, compare, horizons


def tiny():
    return sequential_spec(name="tiny", vocab_size=128, hidden_dim=64, intermediate_dim=128,
                           num_layers=3, num_heads=4, num_kv_heads=2, head_dim=16)


def test_delta_gate():
    torch.manual_seed(9)
    spec = tiny()
    base = GraphModel(spec).eval()
    op = dict(op="add_loop", blocks=["block_1"], iterations=2, delta_gate=True)
    result = apply_op(spec, base.state_dict(), op)
    assert result.label == "exact"
    child = GraphModel(ArchitectureSpec.from_yaml(result.spec.to_yaml())).eval()
    child.load_state_dict(result.state_dict)
    ids = torch.randint(128, (2, 8))
    torch.testing.assert_close(child(ids), base(ids), rtol=0, atol=0)
    child(ids).square().mean().backward()
    gate = child.delta_gates["loop_block_1"]
    assert gate.grad.abs().sum() > 0
    plain = apply_op(spec, base.state_dict(), dict(op, delta_gate=False))
    assert "delta_gate" not in plain.spec.to_dict()["recurrence"][0]
    assert estimate(result.spec).params == estimate(plain.spec).params + 64
    assert estimate(result.spec).params == child.num_params()
    fixed = GraphModel(plain.spec).eval()
    fixed.load_state_dict(plain.state_dict)
    with torch.no_grad():
        gate.fill_(1)
        torch.testing.assert_close(child(ids), fixed(ids), atol=1e-5, rtol=1e-5)
        assert torch.equal(child.generate(ids, 3), child.generate(ids, 3, use_cache=False))
    for bad in [dict(adaptive=True), dict(iterations=3), dict(reinject_input=True),
                dict(share_weights=False), dict(blocks=["block_0", "block_1"])]:
        with pytest.raises(SpecError):
            apply_op(spec, base.state_dict(), dict(op, **bad))


def test_comparisons():
    spec = tiny()
    def run(ratio):
        steps = horizons(16384, ratio)
        out = dict(spec=spec.to_dict(), data_fingerprint="locked", trained_tokens=steps[-1],
                   train_flops_per_token=ratio,
                   evals={str(n): dict(tokens=n, val_loss=2., retention_loss=2.) for n in steps})
        checked(out, steps, spec.fingerprint(), "locked")
        return out, steps
    ref, controls = run(1)
    out, steps = run(1.027)
    assert len(compare(out, ref, steps, controls)) == 3
    with pytest.raises(RuntimeError):
        checked(dict(out, stopped_early=True), steps, spec.fingerprint(), "locked")
    with pytest.raises(RuntimeError):
        checked(out, steps, spec.fingerprint(), "wrong")
    with pytest.raises(RuntimeError):
        compare(dict(out, train_flops_per_token=2), ref, steps, controls)


def test_train_ablate_restore(tmp_path):
    from data_pipeline.token_data import synthetic_corpus
    from experiments.candidate_runner import (RunnerEnv, data_fingerprint, load_checkpoint,
                                               run_job, save_checkpoint)

    synthetic_corpus(tmp_path, 128, n_train=1024, n_eval=256)
    env = RunnerEnv(data_dir=str(tmp_path),
                    train=dict(batch_size=2, seq_len=16, lr=0.001, warmup_tokens=0,
                               grad_checkpointing=True, new_param_lr_mult=10),
                    eval=dict(select_tokens=64, retention_tokens=64, eval_batch=2, seq_len=16))
    spec = tiny()
    base = GraphModel(spec)
    save_checkpoint(tmp_path / "root", spec, base.state_dict())
    op = dict(op="add_loop", blocks=["block_1"], iterations=2, delta_gate=True)
    fp = apply_op(spec, base.state_dict(), op).spec.fingerprint()
    dataset = data_fingerprint(tmp_path)
    job = dict(kind="heal", job_id="cpu", parent_ckpt=str(tmp_path / "root"),
               proposal=dict(kind="modify", parent="root", ops=[op]),
               out_ckpt=str(tmp_path / "child"), tokens=128, eval_at=[64, 128],
               expected_data=dataset, expected_graph=fp, ablate_gate=True, offset=0)
    with pytest.raises(RuntimeError, match="locked fingerprint"):
        run_job(dict(job, expected_data="changed"), env)
    with pytest.raises(RuntimeError, match="Migrated graph"):
        run_job(dict(job, expected_graph="changed"), env)
    out = run_job(job, env)
    checked(out, [64, 128], fp, dataset)
    assert out["gate_off"]["val_loss"] > 0
    _, sd, _ = load_checkpoint(job["out_ckpt"])
    rms = sd["delta_gates.loop_block_1"].square().mean().sqrt().item()
    assert rms > 0
    assert out["gate_rms"]["loop_block_1"] == pytest.approx(rms)
