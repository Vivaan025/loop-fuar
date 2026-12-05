"""Counterfactual measurement of the value of one extra loop on one token.

For a base schedule ``M`` and a (loop, token) pair ``(r, i)`` we compare two runs of the same
model on the same input that differ only in whether token ``i`` is updated in loop ``r``:

    Delta_{r,i}[j] = loss_j(without the update) - loss_j(with the update)

``Delta[i]`` is the token's *self-value*; ``sum_{j>i} w_ij Delta[j]`` is its *future-value*.
Positive means the update helped. Everything after loop ``r`` is replayed with the base
schedule held fixed, so later tokens can read the changed representation.

The pair is sampled regardless of whether the base schedule selected it: if ``M[r,i] = 0`` the
counterfactual adds the update, if ``M[r,i] = 1`` it removes it. Either way the measured
quantity is the marginal value of that update given the rest of the schedule, and the sampled
tokens are an unbiased draw from the states the schedule produces.

Cost: the base pass already evaluates the block on every token, so the flipped state after
loop ``r`` is available for free; each counterfactual only replays loops ``r+1 .. R-1``.
"""

from __future__ import annotations

from typing import Optional

import torch

from .model import LoopedTransformer


@torch.no_grad()
def flip_window_deltas(
    model: LoopedTransformer,
    h_after: torch.Tensor,  # [B, T, d] base state after loop r
    h_alt: torch.Tensor,  # [B, T, d] each token's state after loop r had its mask bit been flipped
    r: int,
    masks: torch.Tensor,  # [B, R, T] base schedule (only loops > r are used)
    targets: torch.Tensor,  # [B, T]
    base_loss: torch.Tensor,  # [B, T] per-token loss of the base run
    b_idx: torch.Tensor,  # [N] sequence index of each counterfactual
    t_idx: torch.Tensor,  # [N] token whose bit is flipped
    window: int,
    chunk: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns ``(delta, valid)``, both [N, window+1].

    ``delta[n, o] = base_loss - counterfactual_loss`` at position ``t_idx[n] + o``; ``valid``
    marks offsets that fall inside the sequence (invalid entries are zero).
    """
    T = h_after.shape[1]
    dev = h_after.device
    last = r == model.R - 1  # a final-loop flip cannot reach any other token
    offs = torch.arange(1 if last else window + 1, device=dev)
    N = b_idx.numel()
    delta = torch.zeros(N, window + 1, device=dev)
    valid = torch.zeros(N, window + 1, dtype=torch.bool, device=dev)
    for s in range(0, N, chunk):
        b, t = b_idx[s : s + chunk], t_idx[s : s + chunk]
        ar = torch.arange(b.numel(), device=dev)
        h = h_after[b]  # advanced indexing -> a copy
        h[ar, t] = h_alt[b, t]
        if not last:
            h = model.run_loops(h, r + 1, masks[b])
        pos = t[:, None] + offs[None, :]
        ok = pos < T
        pos = pos.clamp(max=T - 1)
        rows = ar[:, None]
        loss = model.token_nll(h[rows, pos], targets[b[:, None], pos])
        d = (base_loss[b[:, None], pos] - loss) * ok
        delta[s : s + chunk, : offs.numel()] = d
        valid[s : s + chunk, : offs.numel()] = ok
    if last:
        pos = t_idx[:, None] + torch.arange(window + 1, device=dev)[None, :]
        valid = pos < T  # offsets > 0 are exact zeros, and valid
    return delta, valid


@torch.no_grad()
def measure_batch(
    model: LoopedTransformer,
    x: torch.Tensor,
    y: torch.Tensor,
    masks: torch.Tensor,
    samples_per_loop: int,
    window: int,
    chunk: int = 64,
    generator: Optional[torch.Generator] = None,
    null_per_batch: int = 0,
) -> dict:
    """Sample (loop, token) pairs under the base schedule ``masks`` and measure their value.

    Only tokens with a complete future window (``i + window < T``) are sampled so that
    future-values are comparable across positions. Returns CPU tensors, one row per sample:

    h, last_delta   [N, d]   decision-time features: state and most recent update of the token
    loop, pos       [N]      which loop / position was flipped
    selected        [N]      whether the base schedule had selected it (removal counterfactual)
    delta           [N, W+1] loss(without) - loss(with) at offsets 0..W
    entropy         [N]      entropy of the token's prediction at decision time
    base_loss       [N]      the token's own loss under the base schedule
    token, seq      [N]      input token id / index of the sequence within the batch
    null_abs        [n0]     |delta| of no-op counterfactuals (numerical noise floor)
    """
    from .policies import prediction_entropy

    B, T = x.shape
    dev = x.device
    cfg = model.cfg
    n = min(samples_per_loop, T - window)
    if n <= 0:
        raise ValueError("future window leaves no token with a complete window")
    out = model(x, y, masks=masks, trace=True)
    rec: dict[str, list] = {k: [] for k in ("h", "last_delta", "loop", "pos", "selected", "delta", "entropy", "base_loss", "token", "seq")}
    b_idx = torch.arange(B, device=dev).repeat_interleave(n)
    for r in range(cfg.min_loops, cfg.max_loops):
        noise = torch.rand(B, T - window, generator=generator)
        t_idx = noise.argsort(dim=1)[:, :n].reshape(-1).to(dev)  # without replacement
        m_r = masks[:, r].unsqueeze(-1)
        h_alt = torch.where(m_r, out.states[r], out.cands[r])
        delta, _ = flip_window_deltas(
            model, out.states[r + 1], h_alt, r, masks, y, out.token_loss, b_idx, t_idx, window, chunk
        )
        selected = masks[b_idx, r, t_idx]
        delta = torch.where(selected[:, None], -delta, delta)
        h_feat = out.states[r][b_idx, t_idx]
        rec["h"].append(h_feat.half().cpu())
        rec["last_delta"].append(out.last_deltas[r][b_idx, t_idx].half().cpu())
        rec["loop"].append(torch.full((b_idx.numel(),), r, dtype=torch.int8))
        rec["pos"].append(t_idx.to(torch.int32).cpu())
        rec["selected"].append(selected.cpu())
        rec["delta"].append(delta.float().cpu())
        rec["entropy"].append(prediction_entropy(model, h_feat).float().cpu())
        rec["base_loss"].append(out.token_loss[b_idx, t_idx].float().cpu())
        rec["token"].append(x[b_idx, t_idx].to(torch.int32).cpu())
        rec["seq"].append(b_idx.to(torch.int32).cpu())
    result = {k: torch.cat(v) for k, v in rec.items()}
    if null_per_batch > 0 and cfg.min_loops < cfg.max_loops:
        r = cfg.min_loops  # longest replay -> largest accumulated numerical error
        nb = torch.randint(0, B, (null_per_batch,), generator=generator).to(dev)
        nt = torch.randint(0, T - window, (null_per_batch,), generator=generator).to(dev)
        d0, _ = flip_window_deltas(
            model, out.states[r + 1], out.states[r + 1], r, masks, y, out.token_loss, nb, nt, window, chunk
        )
        result["null_abs"] = d0.abs().flatten().cpu()
    else:
        result["null_abs"] = torch.zeros(0)
    return result


def load_shards(cf_dir: str, split: str) -> dict:
    """Concatenate all shards of a split written by ``fuar.collect``."""
    from pathlib import Path

    paths = sorted(Path(cf_dir, split).glob("shard_*.pt"))
    if not paths:
        raise FileNotFoundError(f"no counterfactual shards in {Path(cf_dir, split)} - run fuar.collect first")
    shards = [torch.load(p, map_location="cpu", weights_only=True) for p in paths]
    return {k: torch.cat([s[k] for s in shards]) for k in shards[0]}


def utility_targets(delta: torch.Tensor, window: int = 0, gamma: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Split recorded loss changes [N, W+1] into (self-value, future-value).

    future = sum_{o=1..window} gamma^(o-1) * delta[:, o]   (window = 0 -> all recorded offsets)
    """
    W = delta.shape[1] - 1
    window = W if window <= 0 else min(window, W)
    weights = gamma ** torch.arange(window, dtype=delta.dtype)
    return delta[:, 0], (delta[:, 1 : window + 1] * weights).sum(1)


@torch.no_grad()
def joint_vs_single(
    model: LoopedTransformer,
    x: torch.Tensor,
    y: torch.Tensor,
    masks: torch.Tensor,
    r: int,
    set_size: int,
    n_sets: int,
    generator: Optional[torch.Generator] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Interaction test for the Top-K independence assumption.

    For random sets ``S`` of ``set_size`` tokens that the base schedule did not select in loop
    ``r``, returns ``(joint, additive)`` [B, n_sets]: the total sequence loss reduction from
    updating all of ``S`` together, and the sum of the reductions from updating each member
    alone. ``joint == additive`` iff token benefits are independent.
    """
    B, T = x.shape
    dev = x.device
    out = model(x, y, masks=masks, trace=True)
    base = out.token_loss.sum(1)  # [B]
    h_after, cand = out.states[r + 1], out.cands[r]
    joint = torch.zeros(B, n_sets)
    additive = torch.zeros(B, n_sets)

    def total_loss(flip: torch.Tensor) -> torch.Tensor:  # flip: [B, T] bool
        h = torch.where(flip.unsqueeze(-1), cand, h_after)
        h = model.run_loops(h, r + 1, masks)
        return model.token_nll(h, y).sum(1)

    free = ~masks[:, r]
    for s in range(n_sets):
        noise = torch.rand(B, T, generator=generator).to(dev).masked_fill(~free, -1.0)
        order = noise.argsort(dim=1, descending=True)[:, :set_size]  # [B, k]
        ok = torch.gather(free, 1, order)  # guards sequences with fewer than k free tokens
        flip = torch.zeros(B, T, dtype=torch.bool, device=dev).scatter(1, order, ok)
        joint[:, s] = (base - total_loss(flip)).cpu()
        acc = torch.zeros(B, device=dev)
        for j in range(set_size):
            one = torch.zeros(B, T, dtype=torch.bool, device=dev).scatter(1, order[:, j : j + 1], ok[:, j : j + 1])
            acc += base - total_loss(one)
        additive[:, s] = acc.cpu()
    return joint, additive
