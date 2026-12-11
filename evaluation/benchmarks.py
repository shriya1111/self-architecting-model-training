"""Capability benchmarks on fixed subsets (secondary metrics).

Multiple choice (ARC-Easy, HellaSwag, PIQA, MMLU subset): pick the option with
the highest length-normalised log-likelihood. GSM8K subset (FIX 6): greedy
generation, exact match on the final number.

Items are prepared once (data_pipeline/prepare.py) as JSONL:
  {"context": str, "options": [str, ...], "label": int}          (multiple choice)
  {"question": str, "answer": str}                                  (gsm8k)
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable, Optional

import torch
import torch.nn.functional as F

from model.graph_model import GraphModel


def load_jsonl(path: str | Path, limit: Optional[int] = None) -> list[dict]:
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    return rows[:limit] if limit else rows


@torch.no_grad()
def option_logprob(model: GraphModel, ctx_ids: list[int], opt_ids: list[int], device="cpu") -> tuple[float, int]:
    ids = torch.tensor([ctx_ids + opt_ids], device=device)
    logits = model(ids[:, :-1]).float()
    lp = F.log_softmax(logits, -1)
    tgt = ids[:, 1:]
    tok_lp = lp.gather(-1, tgt[..., None])[0, :, 0]
    return float(tok_lp[len(ctx_ids) - 1:].sum()), len(opt_ids)


@torch.no_grad()
def multiple_choice_accuracy(model: GraphModel, items: list[dict], encode: Callable[[str], list[int]],
                             device="cpu", max_len: int = 1024) -> dict:
    model.to(device).eval()
    correct = 0
    for it in items:
        ctx = encode(it["context"])
        scores = []
        for opt in it["options"]:
            o = encode(opt)
            c = ctx[-(max_len - len(o)):]
            lp, n = option_logprob(model, c, o, device)
            scores.append(lp / max(n, 1))
        correct += int(max(range(len(scores)), key=scores.__getitem__) == it["label"])
    return {"accuracy": correct / max(len(items), 1), "n": len(items)}


_NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def _final_number(text: str) -> Optional[str]:
    if "####" in text:
        text = text.split("####")[-1]
    nums = _NUM.findall(text)
    return nums[-1].replace(",", "").rstrip(".") if nums else None


@torch.no_grad()
def gsm8k_accuracy(model: GraphModel, items: list[dict], encode, decode, fewshot: str = "",
                   max_new_tokens: int = 256, device="cpu", eos_token_id: Optional[int] = None) -> dict:
    model.to(device).eval()
    correct = 0
    for it in items:
        prompt = fewshot + f"Question: {it['question']}\nAnswer:"
        ids = torch.tensor([encode(prompt)], device=device)
        out = model.generate(ids, max_new_tokens, eos_token_id=eos_token_id)
        gen = decode(out[0, ids.shape[1]:].tolist()).split("Question:")[0]
        correct += int(_final_number(gen) == _final_number(it["answer"]))
    return {"accuracy": correct / max(len(items), 1), "n": len(items)}


def run_suite(model: GraphModel, bench_dir: str | Path, tokenizer, device="cpu", limits: Optional[dict] = None,
              fewshot_gsm8k: str = "", only_limited: bool = False) -> dict:
    """Run every prepared benchmark found in bench_dir.

    only_limited: run just the benchmarks named in `limits` (each capped at its item
    count); used inside the search, where a full MMLU/GSM8K pass would dwarf training."""
    limits = limits or {}
    bench_dir = Path(bench_dir)
    enc = lambda s: tokenizer.encode(s, add_special_tokens=False)  # noqa: E731
    out = {}
    for name in ("arc_easy", "hellaswag", "piqa", "mmlu"):
        p = bench_dir / f"{name}.jsonl"
        if p.exists() and (name in limits or not only_limited):
            out[name] = multiple_choice_accuracy(model, load_jsonl(p, limits.get(name)), enc, device)["accuracy"]
    p = bench_dir / "gsm8k.jsonl"
    if p.exists() and ("gsm8k" in limits or not only_limited):
        out["gsm8k"] = gsm8k_accuracy(model, load_jsonl(p, limits.get("gsm8k")), enc, tokenizer.decode,
                                      fewshot_gsm8k, device=device, eos_token_id=tokenizer.eos_token_id)["accuracy"]
    return out
