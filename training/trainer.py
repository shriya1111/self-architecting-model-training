"""Shared continued-pretraining loop used by healing, consolidation and baselines.

* next-token prediction (optional KL distillation from a teacher)
* chunked LM-head cross-entropy so 152k-vocabulary logits never materialise
* fixed data order by absolute token offset
* hard runtime limit so jobs stop before their reserved budget is used up
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from data_pipeline.token_data import TokenStream
from migration.optimizer_transfer import load_named_optimizer_state, named_optimizer_state
from model.graph_model import GraphModel


@dataclass
class TrainConfig:
    batch_size: int = 16
    seq_len: int = 1024
    lr: float = 5e-5
    min_lr_ratio: float = 0.1
    warmup_tokens: int = 200_000
    weight_decay: float = 0.1
    betas: tuple = (0.9, 0.95)
    grad_clip: float = 1.0
    ce_chunk: int = 4096
    log_every: int = 10
    distill_alpha: float = 0.0        # weight of KL(teacher || student); 0 = plain NTP
    distill_temperature: float = 1.0
    grad_checkpointing: bool = False
    # parameters a structural change created (new blocks, merge and halting weights) start at
    # zero or at random and need far more movement than pretrained weights: they get lr x this
    new_param_lr_mult: float = 1.0
    # per-channel gates (delta_gates.*) are single scalars starting at zero: Adam moves a parameter by
    # about the learning rate per step, so at the healing lr they could barely open within a run
    gate_lr_mult: Optional[float] = None
    fast_params: tuple = ()


@dataclass
class TrainResult:
    tokens: int = 0
    steps: int = 0
    runtime_s: float = 0.0
    tokens_per_s: float = 0.0
    loss_curve: list = field(default_factory=list)   # (tokens, loss)
    final_loss: Optional[float] = None
    stopped_early: bool = False
    nonfinite: bool = False
    peak_mem_gb: Optional[float] = None


def output_weight(model: GraphModel) -> torch.Tensor:
    return model.lm_head.weight if model.lm_head is not None else model.embed.weight


def chunked_ce(hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, chunk: int = 4096,
               reduction: str = "mean") -> torch.Tensor:
    """Cross-entropy of (hidden @ weight.T) without keeping full logits for backward."""
    h = hidden.reshape(-1, hidden.shape[-1])
    t = targets.reshape(-1)

    def piece(hc, tc, w):
        return F.cross_entropy((hc @ w.T).float(), tc, reduction="sum")

    total = hidden.new_zeros((), dtype=torch.float32)
    for i in range(0, h.shape[0], chunk):
        hc, tc = h[i:i + chunk], t[i:i + chunk]
        if torch.is_grad_enabled():
            total = total + checkpoint(piece, hc, tc, weight, use_reentrant=False)
        else:
            total = total + piece(hc, tc, weight)
    return total / t.numel() if reduction == "mean" else total


def lr_at(tokens_done: int, total_tokens: int, cfg: TrainConfig) -> float:
    if tokens_done < cfg.warmup_tokens:
        return cfg.lr * (tokens_done + 1) / max(cfg.warmup_tokens, 1)
    prog = (tokens_done - cfg.warmup_tokens) / max(total_tokens - cfg.warmup_tokens, 1)
    prog = min(max(prog, 0.0), 1.0)
    return cfg.lr * (cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * prog)))


def train_tokens(model: GraphModel, data: TokenStream, n_tokens: int, offset: int, cfg: TrainConfig,
                 device: str = "cpu", amp_dtype: Optional[torch.dtype] = None,
                 opt_state: Optional[dict] = None, teacher: Optional[GraphModel] = None,
                 max_runtime_s: Optional[float] = None) -> tuple[TrainResult, dict]:
    """Train for n_tokens starting at absolute token `offset`. Returns (result, named optimizer state)."""
    model.to(device).train()
    model.grad_checkpointing = cfg.grad_checkpointing
    fast = set(cfg.fast_params) if cfg.new_param_lr_mult != 1.0 else set()
    def kind(n):
        if cfg.gate_lr_mult is not None and n.startswith("delta_gates."):
            return "gate"
        return "fast" if n in fast else "slow"
    mults = {"slow": 1.0, "fast": cfg.new_param_lr_mult, "gate": cfg.gate_lr_mult}
    groups = []
    for k in ("slow", "fast", "gate"):
        mult = mults[k]
        named = [(n, p) for n, p in model.named_parameters() if kind(n) == k]
        decay = [p for n, p in named if p.dim() >= 2]
        no_decay = [p for n, p in named if p.dim() < 2]
        if decay:
            groups.append({"params": decay, "weight_decay": cfg.weight_decay, "lr_mult": mult})
        if no_decay:
            groups.append({"params": no_decay, "weight_decay": 0.0, "lr_mult": mult})
    opt = torch.optim.AdamW(groups, lr=cfg.lr, betas=cfg.betas)
    if opt_state:
        load_named_optimizer_state(model, opt, opt_state)
    per_step = cfg.batch_size * cfg.seq_len
    steps = max(1, math.ceil(n_tokens / per_step))
    res = TrainResult()
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    W = None
    run_loss, run_n = 0.0, 0
    for step in range(steps):
        done = step * per_step
        for g in opt.param_groups:
            g["lr"] = lr_at(done, steps * per_step, cfg) * g.get("lr_mult", 1.0)
        x, y = data.batch(offset + done, cfg.batch_size, cfg.seq_len, device)
        with torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu",
                            dtype=amp_dtype or torch.bfloat16, enabled=amp_dtype is not None):
            h = model(x, return_hidden=True)
            W = output_weight(model)
            loss = chunked_ce(h, W.to(h.dtype), y, cfg.ce_chunk)
            if model.aux_loss is not None:      # ponder cost of adaptive loops
                loss = loss + model.aux_loss
            if teacher is not None and cfg.distill_alpha > 0:
                with torch.no_grad():
                    t_logits = teacher(x).float()
                s_logits = (h @ W.to(h.dtype).T).float()
                T = cfg.distill_temperature
                kl = F.kl_div(F.log_softmax(s_logits / T, -1), F.log_softmax(t_logits / T, -1),
                              log_target=True, reduction="batchmean") * T * T / x.shape[1]
                loss = (1 - cfg.distill_alpha) * loss + cfg.distill_alpha * kl
        if not torch.isfinite(loss):
            res.nonfinite = True
            break
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        run_loss += float(loss.detach())
        run_n += 1
        res.tokens += per_step
        res.steps += 1
        if run_n == cfg.log_every or step == steps - 1:
            res.loss_curve.append((res.tokens, run_loss / run_n))
            run_loss, run_n = 0.0, 0
        if max_runtime_s is not None and time.time() - t0 > max_runtime_s:
            res.stopped_early = True
            break
    res.runtime_s = time.time() - t0
    res.tokens_per_s = res.tokens / max(res.runtime_s, 1e-9)
    res.final_loss = res.loss_curve[-1][1] if res.loss_curve else None
    if device.startswith("cuda"):
        res.peak_mem_gb = torch.cuda.max_memory_allocated() / 1e9
    model.eval()
    return res, named_optimizer_state(model, opt)
