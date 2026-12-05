"""Datasets: tokenised benchmark corpora stored as flat uint16 token streams.

Built by ``python -m fuar.prepare_data`` from standard benchmarks (WikiText-103, enwik8, PG-19,
CodeSearchNet). ``meta.json`` next to the streams records the tokenizer and, per split, the
number of tokens and the number of benchmark units (words or characters) they encode, which is
what lets a subword model report the benchmark's own metric (word-level perplexity, bits per
character) instead of a tokenizer-specific one.

Two evaluation modes:

* windows (``stride = 0``): fixed, evenly spaced, non-overlapping windows. Fast and
  deterministic; used during training and for policy comparisons on a subset.
* sliding (``stride > 0``): covers *every* token of the split exactly once, each scored with at
  least ``seq_len - stride`` tokens of context. This is the mode for reportable benchmark numbers.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
import torch

from .config import DataConfig


@dataclass
class Batch:
    x: torch.Tensor  # [B, T] input tokens
    y: torch.Tensor  # [B, T] next-token targets
    score: Optional[torch.Tensor] = None  # [B, T] bool: positions that count (None = all)

    def to(self, device) -> "Batch":
        mv = lambda t: None if t is None else t.to(device, non_blocking=True)
        return Batch(mv(self.x), mv(self.y), mv(self.score))


class TokenData:
    def __init__(self, cfg: DataConfig):
        self.cfg = cfg
        self.seq_len = cfg.seq_len
        root = Path(cfg.data_dir)
        meta_path = root / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"{meta_path} not found - run `python -m fuar.prepare_data --config <cfg>` first")
        self.meta = json.loads(meta_path.read_text())
        self.vocab_size = int(self.meta["vocab_size"])
        self.unit = self.meta.get("unit", "token")  # benchmark unit: "word" | "char" | "token"
        self.streams = {s: np.memmap(root / f"{s}.bin", dtype=np.uint16, mode="r") for s in ("train", "val", "test")}

    def tokens_per_unit(self, split: str) -> float:
        """Average number of model tokens per benchmark unit (word / character) in a split."""
        info = self.meta["splits"][split]
        return info["n_tokens"] / info["n_units"]

    def _crop(self, split: str, starts: np.ndarray) -> Batch:
        d, T = self.streams[split], self.seq_len
        tok = torch.from_numpy(np.stack([d[s : s + T + 1].astype(np.int64) for s in starts]))
        return Batch(tok[:, :-1], tok[:, 1:])

    def train_batch(self, batch_size: int, generator: torch.Generator) -> Batch:
        hi = len(self.streams["train"]) - self.seq_len - 1
        return self._crop("train", torch.randint(0, hi, (batch_size,), generator=generator).numpy())

    def eval_batches(self, split: str, batch_size: int, max_batches: int = 0, stride: int = 0) -> Iterator[Batch]:
        T, n = self.seq_len, len(self.streams[split])
        if n < T + 1:
            raise ValueError(f"{split} split has fewer than seq_len + 1 = {T + 1} tokens")
        if stride <= 0:
            n_windows = (n - 1) // T
            n_batches = n_windows // batch_size
            if max_batches and n_batches > max_batches:
                n_batches = max_batches
            if n_batches == 0:
                raise ValueError(f"{split} split is too small for one batch of {batch_size} x {T}")
            # Spread the windows over the whole split rather than taking its beginning.
            chosen = np.linspace(0, n_windows - 1, n_batches * batch_size).astype(np.int64)
            for b in range(n_batches):
                yield self._crop(split, chosen[b * batch_size : (b + 1) * batch_size] * T)
            return
        if stride > T:
            raise ValueError("stride must not exceed seq_len")
        # Window starting at s predicts stream positions s+1 .. s+T. Score only those not yet
        # covered by an earlier window; a final window is aligned to the end of the stream.
        last = n - 1 - T
        starts = list(range(0, last, stride)) + [last]
        if max_batches:
            starts = starts[: max_batches * batch_size]
        covered = 0  # stream positions 1..covered have been scored
        for b in range(0, len(starts), batch_size):
            chunk = np.asarray(starts[b : b + batch_size], dtype=np.int64)
            batch = self._crop(split, chunk)
            score = torch.zeros(len(chunk), T, dtype=torch.bool)
            for i, s in enumerate(chunk):
                score[i, max(covered - int(s), 0) :] = True
                covered = int(s) + T
            batch.score = score
            yield batch


def build_data(cfg: DataConfig) -> TokenData:
    return TokenData(cfg)
