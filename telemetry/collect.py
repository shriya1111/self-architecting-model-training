"""Lightweight telemetry on a small, fixed set of batches (no continuous interpretability).

Per block: residual contribution, activation statistics, MLP neuron utilisation,
gradient and weight norms. Per loop: representation change between iterations
and marginal change per extra iteration. Plus parameters / FLOPs from the spec.
"""
from __future__ import annotations

from collections import defaultdict

import torch

from data_pipeline.token_data import TokenStream
from model.graph_model import GraphModel
from model.graph_validator import estimate
from training.trainer import chunked_ce, output_weight


def collect(model: GraphModel, data: TokenStream, n_batches: int = 2, batch_size: int = 2, seq_len: int = 512,
            device: str = "cpu", offset: int = 0, with_gradients: bool = True) -> dict:
    model.to(device)
    stats = defaultdict(lambda: defaultdict(list))
    loop_prev: dict = {}

    def probe(nid, it, kind, t):
        t = t.detach().float()
        s = stats[nid]
        if kind == "block_in":
            s["_in_norm"].append(t.norm(dim=-1).mean().item())
        elif kind == "mlp_hidden":
            a = t.abs().mean(dim=(0, 1))
            s["neuron_mean_abs"].append(a)
            s["act_std"].append(t.std().item())
            s["act_frac_near_zero"].append((t.abs() < 1e-3).float().mean().item())
        elif kind in ("attn_out", "mlp_out"):
            s[f"{kind}_norm"].append(t.norm(dim=-1).mean().item())
        elif kind == "loop_iter_out":
            if (nid, "prev") in loop_prev and it > 0:
                prev = loop_prev[(nid, "prev")]
                s["iter_change"].append(((t - prev).norm(dim=-1) / prev.norm(dim=-1).clamp_min(1e-6)).mean().item())
            loop_prev[(nid, "prev")] = t

    model.eval()
    with torch.no_grad():
        for b in range(n_batches):
            x, _ = data.batch(offset + b * batch_size * seq_len, batch_size, seq_len, device)
            loop_prev.clear()
            model(x, probe=probe)

    report = {"blocks": {}, "loops": []}
    for nid, s in stats.items():
        r = {}
        if s["_in_norm"]:
            r["stream_norm"] = sum(s["_in_norm"]) / len(s["_in_norm"])
        if s["attn_out_norm"]:
            r["attn_contribution"] = sum(s["attn_out_norm"]) / len(s["attn_out_norm"]) / max(r.get("stream_norm", 1), 1e-6)
        if s["mlp_out_norm"]:
            r["mlp_contribution"] = sum(s["mlp_out_norm"]) / len(s["mlp_out_norm"]) / max(r.get("stream_norm", 1), 1e-6)
        if s["neuron_mean_abs"]:
            a = torch.stack(s["neuron_mean_abs"]).mean(0)
            r["neuron_utilisation"] = float((a > 0.05 * a.max()).float().mean())
            owner = model.spec.node(nid).share_with or nid
            down = model.blocks[owner].mlp.down_proj.weight.detach().float().norm(dim=0).cpu()
            imp = a.cpu() * down                      # activation magnitude x output weight norm
            srt = imp.sort(descending=True).values
            k = max(1, int(0.2 * len(srt)))
            r["importance_top20_share"] = float(srt[:k].sum() / srt.sum().clamp_min(1e-12))
            r["near_dead_frac"] = float((imp < 0.01 * imp.mean()).float().mean())
            r["mlp_neurons"] = int(len(imp))
            r["act_std"] = sum(s["act_std"]) / len(s["act_std"])
            r["act_frac_near_zero"] = sum(s["act_frac_near_zero"]) / len(s["act_frac_near_zero"])
        if s["iter_change"]:
            r["iteration_change"] = sum(s["iter_change"]) / len(s["iter_change"])
        report["blocks"][nid] = {k: round(v, 5) for k, v in r.items()}
    from model.graph_model import loop_key
    for loop in model.spec.recurrence:
        last = report["blocks"].get(loop.blocks[-1], {})
        entry = {"blocks": loop.blocks, "iterations": loop.iterations,
                 "mean_relative_change_per_iteration": last.get("iteration_change")}
        if loop.delta_gate:
            entry["delta_gate"] = True
            gate = model.delta_gates[loop_key(loop)].detach().float()
            entry["gate_rms"] = float(gate.square().mean().sqrt())
        if loop.adaptive:
            entry["adaptive"] = True
            entry["mean_passes_per_token"] = model.last_ponder.get(loop_key(loop))
        report["loops"].append(entry)

    if with_gradients:
        model.train()
        model.zero_grad(set_to_none=True)
        x, y = data.batch(offset, batch_size, seq_len, device)
        h = model(x, return_hidden=True)
        chunked_ce(h, output_weight(model), y).backward()
        for nid in model.spec.node_ids():
            owner = model.spec.node(nid).share_with or nid
            blk = model.blocks[owner]
            g = [p.grad.norm() ** 2 for p in blk.parameters() if p.grad is not None]
            w = [p.detach().norm() ** 2 for p in blk.parameters()]
            report["blocks"].setdefault(nid, {})["grad_norm"] = round(float(sum(g) ** 0.5) if g else 0.0, 6)
            report["blocks"][nid]["weight_norm"] = round(float(sum(w) ** 0.5), 4)
        model.zero_grad(set_to_none=True)
        model.eval()
    est = estimate(model.spec, seq_len)
    report["params"] = est.params
    report["flops_per_token_fwd"] = est.flops_per_token_fwd
    report["effective_depth"] = est.effective_depth
    return report


def compact(report: dict, max_blocks: int = 64) -> dict:
    """Short per-block table for the architect's prompt (keeps tokens and cost down)."""
    rows = []
    for nid, b in list((report or {}).get("blocks", {}).items())[:max_blocks]:
        bits = [nid]
        for key, lab in (("attn_contribution", "attn"), ("mlp_contribution", "mlp"),
                         ("neuron_utilisation", "util"), ("importance_top20_share", "top20%"),
                         ("near_dead_frac", "dead"), ("grad_norm", "grad"), ("iteration_change", "loopchg")):
            if b.get(key) is not None:
                v = b[key]
                bits.append(f"{lab}={v:.3g}")
        rows.append(" ".join(bits))
    return {"legend": "attn/mlp = residual contribution relative to the stream norm; util = share of MLP neurons "
                      "with mean |activation| above 5% of the max; top20% = share of neuron importance "
                      "(activation x output-weight norm) held by the top 20% of neurons; dead = share of neurons "
                      "below 1% of mean importance; grad = gradient norm of the block's parameters; "
                      "loopchg = relative change of the stream per extra loop iteration",
            "blocks": rows, "loops": (report or {}).get("loops", []),
            "params": (report or {}).get("params"), "flops_per_token_fwd": (report or {}).get("flops_per_token_fwd")}


@torch.no_grad()
def mechanism_activity(model: GraphModel, report: dict) -> dict:
    """How much each non-standard mechanism actually does in the trained model.

    merge:<dst>:<src>  weight of an extra input relative to the main input
    loop:<first>       relative change of the stream per extra pass (or extra passes used, if adaptive)
    block:<id>         residual contribution of the block (attention + MLP)
    reinject:<first>   magnitude of the loop-input re-injection
    feedback:<node>    size of the fed-back change relative to the block's input
    """
    from model.graph_model import loop_key
    act = {}
    spec = model.spec
    for c in spec.connections:
        if len(c.from_) < 2:
            continue
        mg = model.merges[c.to]
        for i, src in enumerate(c.from_[1:], start=1):
            if c.merge == "weighted":
                w = mg.weights.detach().float().abs()
                v = float(w[i] / w[0].clamp_min(1e-6))
            elif c.merge == "gated":
                v = float(mg.alpha.detach().float().abs()[i - 1])
            elif c.merge == "concat":
                d = spec.stream_dim(c.to)
                W = mg.proj.weight.detach().float()
                v = float(W[:, i * d:(i + 1) * d].norm() / W[:, :d].norm().clamp_min(1e-6))
            else:
                v = 1.0
            act[f"merge:{c.to}:{src}"] = round(v, 5)
    for loop in spec.recurrence:
        key = loop_key(loop)
        chg = (report.get("blocks", {}).get(loop.blocks[-1], {}) or {}).get("iteration_change")
        if loop.adaptive and key in model.last_ponder and loop.iterations > 1:
            v = (model.last_ponder[key] - 1.0) / (loop.iterations - 1)
        else:
            v = chg if chg is not None else 0.0
        act[f"loop:{loop.blocks[0]}"] = round(float(v), 5)
        if key in model.reinject:
            act[f"reinject:{loop.blocks[0]}"] = round(float(model.reinject[key].abs()), 5)
    for nid, b in (report.get("blocks") or {}).items():
        contrib = (b.get("attn_contribution") or 0.0) + (b.get("mlp_contribution") or 0.0)
        act[f"block:{nid}"] = round(float(contrib), 5)
    for fb in spec.feedback:   # |g(y) - y| / |x|: how much the fed-back signal changes the block's input
        v = float(model.last_feedback.get(fb.node, 0.0))
        act[f"feedback:{fb.node}"] = round(v, 5)
        act[f"block:{fb.via}"] = round(v, 5)
    return act
