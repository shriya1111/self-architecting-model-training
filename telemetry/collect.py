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
    for loop in model.spec.recurrence:
        last = report["blocks"].get(loop.blocks[-1], {})
        report["loops"].append({"blocks": loop.blocks, "iterations": loop.iterations,
                                "mean_relative_change_per_iteration": last.get("iteration_change")})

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
