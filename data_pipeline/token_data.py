"""Pre-tokenised data on disk (uint32 token ids) with deterministic access.

All candidates and controls read training batches by *absolute token offset*,
so every child of a parent and that parent's control see exactly the same
batches in the same order (FIX 2).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


class TokenStream:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.tokens = np.memmap(self.path, dtype=np.uint32, mode="r")
        meta = self.path.with_suffix(".json")
        self.meta = json.loads(meta.read_text()) if meta.exists() else {}

    def __len__(self):
        return len(self.tokens)

    def window(self, offset: int, length: int) -> np.ndarray:
        n = len(self.tokens)
        offset %= n
        if offset + length <= n:
            return np.asarray(self.tokens[offset:offset + length])
        return np.concatenate([self.tokens[offset:], self.tokens[: length - (n - offset)]])

    def batch(self, offset: int, batch_size: int, seq_len: int, device="cpu"):
        """Rows are consecutive windows; the batch consumes batch_size*seq_len tokens."""
        rows = [self.window(offset + i * seq_len, seq_len + 1) for i in range(batch_size)]
        arr = torch.from_numpy(np.stack(rows).astype(np.int64))
        return arr[:, :-1].to(device), arr[:, 1:].to(device)


def write_tokens(path: str | Path, ids: np.ndarray, meta: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.asarray(ids, dtype=np.uint32).tofile(path)
    if meta is not None:
        path.with_suffix(".json").write_text(json.dumps(meta, indent=1))


def synthetic_corpus(dir_: str | Path, vocab: int, n_train: int = 200_000, n_eval: int = 20_000,
                     seed: int = 0) -> dict[str, Path]:
    """Learnable toy data for CPU smoke tests (a noisy order-2 Markov chain).

    Not real language: only used to exercise the pipeline end to end.
    """
    rng = np.random.default_rng(seed)
    trans = rng.dirichlet(np.full(vocab, 0.05), size=(vocab,))
    def gen(n, s):
        r = np.random.default_rng(s)
        out = np.empty(n, dtype=np.uint32)
        out[0] = r.integers(vocab)
        cum = trans.cumsum(1)
        u = r.random(n)
        for i in range(1, n):
            out[i] = min(np.searchsorted(cum[out[i - 1]], u[i]), vocab - 1)
        return out
    dir_ = Path(dir_)
    paths = {}
    for split, n, s in [("train", n_train, 1), ("select", n_eval, 2), ("test", n_eval, 3), ("retention", n_eval, 4)]:
        p = dir_ / f"{split}.bin"
        write_tokens(p, gen(n, seed * 10 + s), {"synthetic": True, "split": split})
        paths[split] = p
    (dir_ / "data_fingerprint.txt").write_text(f"synthetic-v{vocab}-s{seed}-n{n_train}\n")
    return paths
