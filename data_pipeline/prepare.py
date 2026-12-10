"""Pre-tokenise one fixed training mixture and the held-out splits (CPU, free).

    python -m data_pipeline.prepare --config configs/data.yaml --out datasets/qwen3

Writes uint32 token files:
  train.bin                     60/20/15/5 mixture (shuffled in 8k-token chunks)
  select.bin                    held-out selection set (same mixture) - architecture selection
  test.bin                      held-out final test set (same mixture) - used ONCE, at the end
  retention.bin                 held-out general-language set - knowledge retention
  domain_{name}.bin             held-out per-domain validation sets
and benchmark subsets under bench/ (fixed by seed).
Held-out documents are taken from each stream *before* training documents,
so no document appears in more than one split.
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
from pathlib import Path

import numpy as np
import yaml

from .token_data import write_tokens


def stream_docs(src: dict):
    from datasets import load_dataset
    ds = load_dataset(src["repo"], name=src.get("config"), split=src.get("split", "train"), streaming=True)
    lic = set(src.get("licenses") or [])
    for ex in ds:
        if lic and str(ex.get(src.get("license_field", "license"), "")).lower() not in lic:
            continue
        text = ex.get(src["field"])
        if isinstance(text, str) and len(text) >= src.get("min_chars", 200):
            yield text


def tokenize_until(docs, tok, n_tokens: int, eos: int) -> tuple[np.ndarray, int]:
    out, total, used = [], 0, 0
    for d in docs:
        ids = tok(d, add_special_tokens=False).input_ids + [eos]
        out.append(np.asarray(ids, dtype=np.uint32))
        total += len(ids)
        used += 1
        if total >= n_tokens:
            break
    arr = np.concatenate(out) if out else np.zeros(0, np.uint32)
    return arr[:n_tokens], used


def chunk_shuffle(arrays: list[np.ndarray], chunk: int, seed: int) -> np.ndarray:
    chunks = [a[i:i + chunk] for a in arrays for i in range(0, len(a), chunk)]
    random.Random(seed).shuffle(chunks)
    return np.concatenate(chunks) if chunks else np.zeros(0, np.uint32)


def prepare_benchmarks(cfg: dict, out: Path, seed: int):
    from datasets import load_dataset
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    b = cfg.get("benchmarks", {})

    def dump(name, rows):
        rng.shuffle(rows)
        rows = rows[: b.get(name, {}).get("n", 500)]
        with (out / f"{name}.jsonl").open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"  bench {name}: {len(rows)} items")

    if "arc_easy" in b:
        ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
        dump("arc_easy", [{"context": f"Question: {r['question']}\nAnswer:", "options": [" " + t for t in r["choices"]["text"]],
                           "label": r["choices"]["label"].index(r["answerKey"])} for r in ds])
    if "hellaswag" in b:
        ds = load_dataset("Rowan/hellaswag", split="validation")
        dump("hellaswag", [{"context": r["ctx"], "options": [" " + e for e in r["endings"]], "label": int(r["label"])}
                           for r in ds])
    if "piqa" in b:
        ds = load_dataset(b["piqa"].get("repo", "ybisk/piqa"), split="validation")
        dump("piqa", [{"context": f"Goal: {r['goal']}\nSolution:", "options": [" " + r["sol1"], " " + r["sol2"]],
                       "label": int(r["label"])} for r in ds])
    if "mmlu" in b:
        ds = load_dataset("cais/mmlu", "all", split="test")
        dump("mmlu", [{"context": f"{r['question']}\n" + "".join(f"{l}. {c}\n" for l, c in zip("ABCD", r["choices"]))
                       + "Answer:", "options": [" A", " B", " C", " D"], "label": int(r["answer"])} for r in ds])
    if "gsm8k" in b:
        ds = load_dataset("openai/gsm8k", "main", split="test")
        dump("gsm8k", [{"question": r["question"], "answer": r["answer"]} for r in ds])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=1.0, help="multiply every token count (e.g. 0.001 for a dry run)")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    out = Path(args.out)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["tokenizer"])
    eos = tok.eos_token_id
    seed = cfg.get("seed", 0)
    S = lambda n: int(n * args.scale)  # noqa: E731
    total_train = S(cfg["train_tokens"])
    held = {k: S(v) for k, v in cfg["heldout_tokens"].items()}  # select / test per category share
    train_parts, select_parts, test_parts, manifest = [], [], [], {}
    for name, src in cfg["sources"].items():
        share = src["share"]
        docs = stream_docs(src)
        sel, n1 = tokenize_until(docs, tok, int(held["select"] * share), eos)
        tst, n2 = tokenize_until(docs, tok, int(held["test"] * share), eos)
        dom, n3 = tokenize_until(docs, tok, held["domain"], eos)
        ret = None
        if src.get("retention"):
            ret, _ = tokenize_until(docs, tok, held["retention"], eos)
            write_tokens(out / "retention.bin", ret, {"source": name})
        tr, n4 = tokenize_until(docs, tok, int(total_train * share), eos)
        write_tokens(out / f"domain_{name}.bin", dom, {"source": name})
        select_parts.append(sel)
        test_parts.append(tst)
        train_parts.append(tr)
        manifest[name] = {"repo": src["repo"], "config": src.get("config"), "share": share,
                          "train_tokens": int(len(tr)), "docs": {"select": n1, "test": n2, "domain": n3, "train": n4}}
        print(f"{name}: train {len(tr):,} tokens, select {len(sel):,}, test {len(tst):,}")
    write_tokens(out / "train.bin", chunk_shuffle(train_parts, 8192, seed), {"mixture": manifest})
    write_tokens(out / "select.bin", chunk_shuffle(select_parts, 8192, seed + 1), {"split": "select"})
    write_tokens(out / "test.bin", chunk_shuffle(test_parts, 8192, seed + 2), {"split": "test"})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    if cfg.get("benchmarks"):
        prepare_benchmarks(cfg, out / "bench", seed)


if __name__ == "__main__":
    import os
    import sys
    main()
    sys.stdout.flush()
    os._exit(0)  # streaming readers can leave non-daemon threads behind
