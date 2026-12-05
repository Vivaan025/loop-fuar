"""Allocation policies: which tokens receive each extra loop.

Every policy produces a score per token; a :class:`Selector` turns scores into a mask under a
compute budget. The budget ``rate`` is the fraction of tokens updated in each extra loop, so the
average number of block applications per token is ``min_loops + rate * (R - min_loops)``.

Selection rules
---------------
``topk``       exactly ``round(rate * T)`` tokens per sequence. Needs the whole sequence to rank,
               so it is the right rule for scoring full sequences but is *not* causal.
``threshold``  token ``i`` is selected iff ``score_i > tau_r``, with one threshold per loop
               calibrated on held-out data to hit the target rate. Decisions depend only on the
               prefix, so this rule can be executed during incremental decoding.
"""

from __future__ import annotations

from typing import Optional, Union

import torch

from .config import PolicyConfig
from .counterfactual import flip_window_deltas
from .model import LoopedTransformer
from .utility import UtilityEstimator, load_estimator

Rate = Union[float, torch.Tensor]


def topk_mask(scores: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Boolean mask selecting the ``k[b]`` highest-scoring entries of each row. scores: [B, T]."""
    order = scores.argsort(dim=1, descending=True)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(scores.shape[1], device=scores.device).expand_as(order))
    return rank < k.view(-1, 1)


def budget_k(rate: Rate, B: int, T: int, device: torch.device) -> torch.Tensor:
    r = torch.as_tensor(rate, dtype=torch.float32, device=device).expand(B)
    return torch.round(r * T).long().clamp(0, T)


def sample_random_masks(
    B: int,
    T: int,
    R: int,
    min_loops: int,
    rate: Rate,
    device: torch.device,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Uniformly random schedule [B, R, T] with exactly round(rate*T) updates per extra loop."""
    masks = torch.ones(B, R, T, dtype=torch.bool, device=device)
    k = budget_k(rate, B, T, device)
    for r in range(min_loops, R):
        noise = torch.rand(B, T, generator=generator, device=generator.device if generator else device)
        masks[:, r] = topk_mask(noise.to(device), k)
    return masks


class Selector:
    def __init__(self, rate: Rate = 0.5, mode: str = "topk"):
        if mode not in ("topk", "threshold"):
            raise ValueError(f"unknown selection mode {mode!r}")
        self.rate = rate
        self.mode = mode
        self.thresholds: dict[int, float] = {}
        self.calibrating = False
        self._acc: dict[int, list[float]] = {}

    def start_calibration(self) -> None:
        self.calibrating, self._acc, self.thresholds = True, {}, {}

    def finish_calibration(self) -> None:
        self.thresholds = {r: sum(v) / len(v) for r, v in self._acc.items()}
        self.calibrating = False

    def __call__(self, r: int, scores: torch.Tensor) -> torch.Tensor:
        B, T = scores.shape
        if self.mode == "topk":
            return topk_mask(scores, budget_k(self.rate, B, T, scores.device))
        if self.calibrating:
            # Pool the batch, pick the cut that realises the target rate, and apply that same
            # cut so that later loops are calibrated on the states thresholding would produce.
            n_keep = int(round(float(self.rate) * B * T))
            if n_keep <= 0:
                tau = float("inf")
            elif n_keep >= B * T:
                tau = float("-inf")
            else:
                top = scores.flatten().float().topk(n_keep + 1).values
                tau = 0.5 * float(top[-1] + top[-2])
            self._acc.setdefault(r, []).append(tau)
            return scores > tau
        if r not in self.thresholds:
            raise RuntimeError("threshold selector used before calibration")
        return scores > self.thresholds[r]


class Policy:
    """Base class. Subclasses implement ``scores``; ``macs_per_token`` is the cost of scoring
    one token in one loop (multiply-accumulates), charged to the policy in FLOP accounting."""

    name = "policy"
    needs_targets = False
    macs_per_token = 0.0

    def __init__(self, selector: Optional[Selector] = None):
        self.selector = selector or Selector()
        self.model: Optional[LoopedTransformer] = None
        self.idx = self.targets = None

    def begin(self, model: LoopedTransformer, idx: torch.Tensor, targets: Optional[torch.Tensor]) -> None:
        self.model, self.idx, self.targets = model, idx, targets

    def scores(self, r: int, h: torch.Tensor, last_delta: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def select(self, r: int, h: torch.Tensor, last_delta: torch.Tensor) -> torch.Tensor:
        return self.selector(r, self.scores(r, h, last_delta))


class FixedDepthPolicy(Policy):
    """Every token receives exactly ``depth`` loops (``depth = R`` is the full looped model)."""

    def __init__(self, depth: int):
        super().__init__()
        self.depth = depth
        self.name = "full" if depth >= 10**6 else f"fixed{depth}"

    def select(self, r, h, last_delta):
        return torch.full(h.shape[:2], r < self.depth, dtype=torch.bool, device=h.device)


class RandomPolicy(Policy):
    name = "random"

    def __init__(self, selector: Selector, seed: int = 0):
        super().__init__(selector)
        self.gen = torch.Generator().manual_seed(seed)

    def scores(self, r, h, last_delta):
        return torch.rand(h.shape[:2], generator=self.gen).to(h.device)


class EntropyPolicy(Policy):
    """Difficulty-based routing: refine the tokens whose current prediction is most uncertain.

    Note the cost: scoring needs a full vocabulary readout per token per loop.
    """

    name = "entropy"

    def __init__(self, selector: Selector, chunk_tokens: int = 4096):
        super().__init__(selector)
        self.chunk_tokens = chunk_tokens

    def begin(self, model, idx, targets):
        super().begin(model, idx, targets)
        self.macs_per_token = float(model.cfg.d_model * model.cfg.vocab_size)

    def scores(self, r, h, last_delta):
        return prediction_entropy(self.model, h, self.chunk_tokens)


@torch.no_grad()
def prediction_entropy(model: LoopedTransformer, h: torch.Tensor, chunk_tokens: int = 4096) -> torch.Tensor:
    """Entropy (nats) of the next-token distribution read out from states ``h`` [..., d]."""
    flat = h.reshape(-1, h.shape[-1])
    out = []
    for s in range(0, flat.shape[0], chunk_tokens):
        logp = torch.log_softmax(model.readout(flat[s : s + chunk_tokens]).float(), dim=-1)
        out.append(-(logp.exp() * logp).sum(-1))
    return torch.cat(out).view(h.shape[:-1])


class UtilityPolicy(Policy):
    """FUAR: score = alpha * predicted self-value + beta * predicted future-value.

    ``beta = 0`` is the self-value ablation and ``alpha = 0`` the future-value ablation. A head
    whose weight is zero is not evaluated (and not charged). The future head is skipped in the
    final loop, where an update provably cannot affect any other token.
    """

    def __init__(self, selector: Selector, estimator: UtilityEstimator, alpha: float = 1.0, beta: float = 1.0):
        super().__init__(selector)
        self.est, self.alpha, self.beta = estimator, alpha, beta
        self.name = "fuar" if alpha and beta else ("self" if alpha else "future")
        self.gen = torch.Generator().manual_seed(0)
        self.macs_per_token = (estimator.self_head.macs() if alpha else 0.0) + (
            estimator.future_head.macs() if beta else 0.0
        )

    def scores(self, r, h, last_delta):
        B, T = h.shape[:2]
        rate = torch.as_tensor(self.selector.rate, dtype=torch.float32, device=h.device).expand(B)
        rate = rate.view(B, 1).expand(B, T)
        score = torch.zeros(B, T, device=h.device)
        if self.alpha:
            score = score + self.alpha * self.est.self_value(h, last_delta, r, rate).float()
        if self.beta and r < self.model.R - 1:
            score = score + self.beta * self.est.future_value(h, last_delta, r, rate).float()
        elif not self.alpha:
            # Future-only ablation in the final loop: every token has future-value exactly zero,
            # so there is nothing to rank. Allocate at random rather than by an index artefact.
            score = torch.rand(B, T, generator=self.gen).to(h.device)
        return score


class OraclePolicy(Policy):
    """Scores tokens by their *measured* single-token counterfactual value (uses the targets).

    For loop ``r`` the reference is "no token updated in loop r, every token updated in all
    later loops"; the score of token ``i`` is the loss reduction from additionally updating
    ``i`` in loop ``r``. It is a myopic, single-flip oracle: it ignores interactions between
    simultaneously selected tokens and assumes a full-depth continuation. It separates "is the
    objective right?" from "is the estimator good?", and is far too expensive for real use.
    """

    needs_targets = True

    def __init__(self, selector: Selector, kind: str = "total", window: int = 64, chunk: int = 64):
        super().__init__(selector)
        if kind not in ("self", "future", "total"):
            raise ValueError(kind)
        self.kind, self.window, self.chunk = kind, window, chunk
        self.name = f"oracle_{kind}"

    def scores(self, r, h, last_delta):
        model, B, T = self.model, h.shape[0], h.shape[1]
        if self.targets is None:
            raise RuntimeError("OraclePolicy needs targets")
        cand = model.block_at(r)(h, model.rope_cos[:T], model.rope_sin[:T]).to(h.dtype)
        masks = torch.ones(B, model.R, T, dtype=torch.bool, device=h.device)
        b_idx = torch.arange(B, device=h.device).repeat_interleave(T)
        t_idx = torch.arange(T, device=h.device).repeat(B)
        base_final = model.run_loops(h, r + 1, masks)
        base_loss = model.token_nll(base_final, self.targets)
        delta, valid = flip_window_deltas(
            model, h_after=h, h_alt=cand, r=r, masks=masks, targets=self.targets, base_loss=base_loss,
            b_idx=b_idx, t_idx=t_idx, window=self.window, chunk=self.chunk,
        )  # [B*T, W+1]
        delta = delta * valid
        self_v, future_v = delta[:, 0], delta[:, 1:].sum(1)
        score = {"self": self_v, "future": future_v, "total": self_v + future_v}[self.kind]
        return score.view(B, T)


def build_policy(
    cfg: PolicyConfig,
    name: Optional[str] = None,
    rate: Optional[float] = None,
    selection: Optional[str] = None,
    estimator: Optional[UtilityEstimator] = None,
    device: Union[str, torch.device] = "cpu",
) -> Policy:
    """Policy names: full | fixed<k> | random | entropy | self | future | fuar | utility |
    oracle_self | oracle_future | oracle_total."""
    name = name or cfg.name
    sel = Selector(cfg.rate if rate is None else rate, selection or cfg.selection)
    if name == "full":
        return FixedDepthPolicy(10**6)
    if name == "fixed":
        return FixedDepthPolicy(cfg.depth)
    if name.startswith("fixed"):
        return FixedDepthPolicy(int(name[5:]))
    if name == "random":
        return RandomPolicy(sel, cfg.seed)
    if name == "entropy":
        return EntropyPolicy(sel)
    if name in ("self", "future", "fuar", "utility"):
        if estimator is None:
            if not cfg.utility_ckpt:
                raise ValueError(f"policy {name!r} needs policy.utility_ckpt (train it with fuar.train_utility)")
            estimator = load_estimator(cfg.utility_ckpt, device)
        alpha, beta = {"self": (1.0, 0.0), "future": (0.0, 1.0), "fuar": (1.0, 1.0), "utility": (cfg.alpha, cfg.beta)}[name]
        return UtilityPolicy(sel, estimator, alpha, beta)
    if name.startswith("oracle"):
        kind = name.split("_", 1)[1] if "_" in name else cfg.oracle_kind
        return OraclePolicy(sel, kind, cfg.oracle_window, cfg.oracle_chunk)
    raise ValueError(f"unknown policy {name!r}")
