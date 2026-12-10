"""Held-out next-token loss (primary selection metric) and knowledge retention."""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F

from data_pipeline.token_data import TokenStream
from model.graph_model import GraphModel
from training.trainer import chunked_ce, output_weight


@torch.no_grad()
def eval_loss(model: GraphModel, data: TokenStream, n_tokens: int, batch_size: int = 8, seq_len: int = 1024,
              device: str = "cpu", amp_dtype=None, offset: int = 0) -> dict:
    """Mean NLL over the first n_tokens of a held-out split (deterministic)."""
    model.to(device).eval()
    per = batch_size * seq_len
    steps = max(1, n_tokens // per)
    total, count, per_batch = 0.0, 0, []
    for s in range(steps):
        x, y = data.batch(offset + s * per, batch_size, seq_len, device)
        with torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu",
                            dtype=amp_dtype or torch.bfloat16, enabled=amp_dtype is not None):
            h = model(x, return_hidden=True)
            loss_sum = chunked_ce(h, output_weight(model).to(h.dtype), y, reduction="sum")
        total += float(loss_sum)
        count += y.numel()
        per_batch.append(float(loss_sum) / y.numel())
    mean = total / count
    se = (torch.tensor(per_batch).std().item() / math.sqrt(len(per_batch))) if len(per_batch) > 1 else None
    return {"loss": mean, "ppl": math.exp(min(mean, 50)), "tokens": count, "stderr": se}


@torch.no_grad()
def teacher_kl(student: GraphModel, teacher: GraphModel, data: TokenStream, n_tokens: int,
               batch_size: int = 4, seq_len: int = 512, device: str = "cpu", amp_dtype=None) -> float:
    """Mean per-token KL(teacher || student): optional, used selectively (it costs a teacher pass)."""
    student.to(device).eval()
    teacher.to(device).eval()
    per = batch_size * seq_len
    total, count = 0.0, 0
    for s in range(max(1, n_tokens // per)):
        x, _ = data.batch(s * per, batch_size, seq_len, device)
        with torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu",
                            dtype=amp_dtype or torch.bfloat16, enabled=amp_dtype is not None):
            ls, lt = student(x).float(), teacher(x).float()
        kl = F.kl_div(F.log_softmax(ls, -1), F.log_softmax(lt, -1), log_target=True, reduction="sum")
        total += float(kl)
        count += x.numel()
    return total / count


def evaluate_point(model: GraphModel, streams: dict[str, TokenStream], cfg: dict, device="cpu",
                   amp_dtype=None, domains: Optional[dict[str, TokenStream]] = None) -> dict:
    """Metrics recorded at checkpoints A / B / C: selection loss + retention loss (+ domains)."""
    out = {}
    sel = eval_loss(model, streams["select"], cfg["select_tokens"], cfg["eval_batch"], cfg["seq_len"],
                    device, amp_dtype)
    out["val_loss"], out["val_stderr"] = sel["loss"], sel["stderr"]
    ret = eval_loss(model, streams["retention"], cfg["retention_tokens"], cfg["eval_batch"], cfg["seq_len"],
                    device, amp_dtype)
    out["retention_loss"] = ret["loss"]
    for name, st in (domains or {}).items():
        out[f"domain_{name}"] = eval_loss(model, st, cfg.get("domain_tokens", cfg["retention_tokens"]),
                                          cfg["eval_batch"], cfg["seq_len"], device, amp_dtype)["loss"]
    return out
