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
import hashlib
import itertools
import json
import random
import time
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


class TokenizedDocs:
    """Tokenises a document stream in batches (the fast tokenizer parallelises a batch
    across all cores) and hands out one document at a time, so consecutive splits
    still take consecutive, non-overlapping documents."""

    def __init__(self, docs, tok, eos: int, batch: int = 512):
        self.docs, self.tok, self.eos, self.batch = iter(docs), tok, eos, batch
        self.buf: list[list[int]] = []
        self.exhausted = False

    def next(self):
        if not self.buf and not self.exhausted:
            texts = list(itertools.islice(self.docs, self.batch))
            if not texts:
                self.exhausted = True
            else:
                ids = self.tok(texts, add_special_tokens=False).input_ids
                self.buf = [x + [self.eos] for x in reversed(ids)]
        return self.buf.pop() if self.buf else None


def tokenize_until(docs: TokenizedDocs, n_tokens: int) -> tuple[np.ndarray, int]:
    out, total, used = [], 0, 0
    while total < n_tokens:
        ids = docs.next()
        if ids is None:
            break
        out.append(np.asarray(ids, dtype=np.uint32))
        total += len(ids)
        used += 1
    arr = np.concatenate(out) if out else np.zeros(0, np.uint32)
    return arr[:n_tokens], used


def chunk_shuffle(arrays: list[np.ndarray], chunk: int, seed: int) -> np.ndarray:
    chunks = [a[i:i + chunk] for a in arrays for i in range(0, len(a), chunk)]
    random.Random(seed).shuffle(chunks)
    return np.concatenate(chunks) if chunks else np.zeros(0, np.uint32)


def prepare_benchmarks(cfg: dict, out: Path, seed: int) -> dict:
    """Fixed benchmark subsets. A benchmark that fails to download is reported, not fatal."""
    out.mkdir(parents=True, exist_ok=True)
    status = {}
    for name in cfg.get("benchmarks", {}):
        try:
            _prepare_benchmark(name, cfg, out, seed)
            status[name] = "ok"
        except Exception as e:  # noqa: BLE001
            status[name] = f"failed: {type(e).__name__}: {str(e)[:200]}"
            print(f"  bench {name}: {status[name]}", flush=True)
    return status


def _prepare_benchmark(only: str, cfg: dict, out: Path, seed: int):
    from datasets import load_dataset
    rng = random.Random(seed)
    b = {k: v for k, v in cfg.get("benchmarks", {}).items() if k == only}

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


def active_sources(cfg: dict) -> dict:
    """Enabled sources with shares renormalised to sum to 1.

    A disabled source (e.g. gated code data that isn't available yet) is left out
    and the others keep their relative proportions: 60/20/5 -> 70.6/23.5/5.9.
    """
    srcs = {k: dict(v) for k, v in cfg["sources"].items() if v.get("enabled", True)}
    total = sum(v["share"] for v in srcs.values())
    for v in srcs.values():
        v["share"] = v["share"] / total
    return srcs


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def prepare(cfg: dict, out: str | Path, scale: float = 1.0) -> dict:
    """Build every split. Returns the manifest; also writes data_fingerprint.txt.

    The fingerprint hashes the exact token files, so every job can prove it trained
    on the same data (candidates, controls and the matched baseline alike).
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for old in list(out.glob("*.bin")) + list(out.glob("*.json")) + list(out.glob("data_fingerprint.txt")):
        old.unlink()  # never mix files from an earlier mixture
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["tokenizer"])
    eos = tok.eos_token_id
    seed = cfg.get("seed", 0)
    S = lambda n: int(n * scale)  # noqa: E731
    total_train = S(cfg["train_tokens"])
    held = {k: S(v) for k, v in cfg["heldout_tokens"].items()}  # select / test per category share
    srcs = active_sources(cfg)
    excluded = sorted(set(cfg["sources"]) - set(srcs))
    train_parts, select_parts, test_parts, mixture = [], [], [], {}
    for name, src in srcs.items():
        share = src["share"]
        docs = TokenizedDocs(stream_docs(src), tok, eos)
        sel, n1 = tokenize_until(docs, int(held["select"] * share))
        tst, n2 = tokenize_until(docs, int(held["test"] * share))
        dom, n3 = tokenize_until(docs, held["domain"])
        if src.get("retention"):
            ret, _ = tokenize_until(docs, held["retention"])
            write_tokens(out / "retention.bin", ret, {"source": name})
        t0 = time.time()
        tr, n4 = tokenize_until(docs, int(total_train * share))
        print(f"  {name}: {len(tr) / max(time.time() - t0, 1e-9):,.0f} train tokens/s", flush=True)
        write_tokens(out / f"domain_{name}.bin", dom, {"source": name})
        select_parts.append(sel)
        test_parts.append(tst)
        train_parts.append(tr)
        mixture[name] = {"repo": src["repo"], "config": src.get("config"), "share": round(share, 4),
                         "train_tokens": int(len(tr)), "docs": {"select": n1, "test": n2, "domain": n3, "train": n4}}
        print(f"{name}: train {len(tr):,} tokens, select {len(sel):,}, test {len(tst):,}", flush=True)
        del tr, sel, tst, dom
    write_tokens(out / "train.bin", chunk_shuffle(train_parts, 8192, seed), {"mixture": mixture})
    del train_parts
    write_tokens(out / "select.bin", chunk_shuffle(select_parts, 8192, seed + 1), {"split": "select"})
    write_tokens(out / "test.bin", chunk_shuffle(test_parts, 8192, seed + 2), {"split": "test"})
    hashes = {p.name: file_sha256(p) for p in sorted(out.glob("*.bin"))}
    fingerprint = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16]
    manifest = {"mixture": mixture, "excluded_sources": excluded, "scale": scale, "seed": seed,
                "tokenizer": cfg["tokenizer"], "file_sha256": hashes, "fingerprint": fingerprint}
    if cfg.get("benchmarks"):
        manifest["benchmarks"] = prepare_benchmarks(cfg, out / "bench", seed)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (out / "data_fingerprint.txt").write_text(fingerprint + "\n")
    print(f"data fingerprint {fingerprint}; excluded sources: {excluded or 'none'}", flush=True)
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=1.0, help="multiply every token count (e.g. 0.001 for a dry run)")
    args = ap.parse_args(argv)
    prepare(yaml.safe_load(Path(args.config).read_text()), args.out, args.scale)


if __name__ == "__main__":
    import os
    import sys
    main()
    sys.stdout.flush()
    os._exit(0)  # streaming readers can leave non-daemon threads behind
