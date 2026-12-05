"""Is a token's measured utility stable across independently sampled later schedules?

    PYTHONPATH=. python scripts/schedule_stability.py runs/enwik8_L8_s0
    PYTHONPATH=. python scripts/schedule_stability.py runs/enwik8_s0 --draws 4 --sequences 1024

The counterfactual targets are measured with the schedule of the *later* loops held fixed at one
random draw. A router has to decide before those loops happen, so the part of a target that
changes when the later schedule is re-drawn is noise it can never predict. This script measures
how large that part is.

For validation sequences it fixes the schedule up to and including loop ``r``, picks tokens, and
measures the same single-flip counterfactual (identical methodology to ``fuar.collect``) under
``--draws`` independent re-draws of the schedule of loops ``r+1 .. R-1`` at the same budget.

Reported per loop, for self-value and for future-value at horizons 16/32/64/128 tokens:

* ``ICC``        intraclass correlation (one-way random effects): the share of the variance of a
                 single measurement that belongs to the token and its context rather than to the
                 later-schedule draw. It is an upper bound on the R^2 any estimator can reach on
                 these targets without knowing the later schedule. The real ceiling is lower
                 still, because the estimator also does not see the following text.
* ``r(draws)``   mean Pearson / Spearman correlation between two draws.
* mean value with a sequence-level bootstrap interval.

The final loop is skipped: no loops follow it, so there is nothing to re-draw.
Read-only apart from writing ``<run>/stability/stability.json``. Needs the GPU for a few minutes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fuar.counterfactual import flip_window_deltas
from fuar.data import build_data
from fuar.policies import sample_random_masks
from fuar.stats import cluster_bootstrap_mean, pearson, spearman
from fuar.utils import environment_info, get_device, load_model

HORIZONS = (16, 32, 64, 128)


def icc_oneway(x: np.ndarray, seq: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:
    """ICC(1) of ``x`` [N tokens, K draws] with a sequence-level bootstrap interval."""
    K = x.shape[1]
    mean_i, within_i = x.mean(1), x.var(1, ddof=1)

    def icc(n, s1, s2, sw):  # from sufficient statistics of the per-token means / variances
        msb = K * (s2 - s1 * s1 / n) / (n - 1)
        msw = sw / n
        return (msb - msw) / (msb + (K - 1) * msw)

    point = icc(float(x.shape[0]), mean_i.sum(), (mean_i**2).sum(), within_i.sum())
    _, inv = np.unique(seq, return_inverse=True)
    cnt = np.bincount(inv).astype(np.float64)
    s1, s2, sw = (np.bincount(inv, weights=w) for w in (mean_i, mean_i**2, within_i))
    draw = np.random.default_rng(seed).integers(0, cnt.size, size=(n_boot, cnt.size))
    boot = icc(cnt[draw].sum(1), s1[draw].sum(1), s2[draw].sum(1), sw[draw].sum(1))
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {"icc": float(point), "ci_lo": float(lo), "ci_hi": float(hi),
            "between_token_std": float(mean_i.std()), "within_token_std": float(np.sqrt(within_i.mean()))}


def pairwise(x: np.ndarray) -> dict:
    K = x.shape[1]
    pairs = [(a, b) for a in range(K) for b in range(a + 1, K)]
    return {"pearson": float(np.mean([pearson(x[:, a], x[:, b]) for a, b in pairs])),
            "spearman": float(np.mean([spearman(x[:, a], x[:, b]) for a, b in pairs]))}


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--draws", type=int, default=4, help="independent later-schedule draws per token")
    ap.add_argument("--sequences", type=int, default=1024, help="validation sequences")
    ap.add_argument("--samples", type=int, default=8, help="tokens per sequence per loop")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--window", type=int, default=128)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.draws < 2:
        raise SystemExit("--draws must be at least 2")

    run = Path(args.run)
    device = get_device()
    torch.backends.cuda.matmul.allow_tf32 = False  # same numerical setting as fuar.collect
    torch.backends.cudnn.allow_tf32 = False
    model, cfg, _ = load_model(str(run / "last.pt"), device)
    data = build_data(cfg.data)
    R, m0, W, K = cfg.model.max_loops, cfg.model.min_loops, args.window, args.draws
    if R - m0 < 2:
        raise SystemExit("needs at least two extra loops")
    gen = torch.Generator().manual_seed(args.seed)
    horizons = [h for h in HORIZONS if h <= W] or [W]
    loops = list(range(m0, R - 1))
    store = {r: {"delta": [], "seq": []} for r in loops}
    n_batches = max(args.sequences // args.batch, 1)
    seq_offset = 0

    for bi, batch in enumerate(data.eval_batches("val", args.batch, n_batches)):
        batch = batch.to(device)
        x, y = batch.x, batch.y
        B, T = x.shape
        n = min(args.samples, T - W)
        rates = torch.rand(B, generator=gen)
        base = sample_random_masks(B, T, R, m0, rates, device, gen)
        b_idx = torch.arange(B, device=device).repeat_interleave(n)
        for r in loops:
            t_idx = torch.rand(B, T - W, generator=gen).argsort(dim=1)[:, :n].reshape(-1).to(device)
            selected = base[b_idx, r, t_idx]
            per_draw = []
            for _ in range(K):
                masks = base.clone()  # loops <= r fixed, loops > r re-drawn at the same budget
                masks[:, r + 1 :] = sample_random_masks(B, T, R, m0, rates, device, gen)[:, r + 1 :]
                out = model(x, y, masks=masks, trace=True)
                h_alt = torch.where(masks[:, r].unsqueeze(-1), out.states[r], out.cands[r])
                delta, _ = flip_window_deltas(model, out.states[r + 1], h_alt, r, masks, y, out.token_loss,
                                              b_idx, t_idx, W, args.chunk)
                per_draw.append(torch.where(selected[:, None], -delta, delta).double().cpu())
            store[r]["delta"].append(torch.stack(per_draw, 1))  # [N, K, W+1]
            store[r]["seq"].append((b_idx + seq_offset).cpu())
        seq_offset += B
        if (bi + 1) % 8 == 0:
            print(f"[stability] {seq_offset:,}/{n_batches * args.batch:,} sequences", flush=True)

    report = {"run": str(run), "max_loops": R, "draws": K, "window": W, "n_sequences": seq_offset,
              "env": environment_info(), "loops": {}}
    print(f"\nrun {run} | max_loops={R} | {seq_offset:,} validation sequences | {K} later-schedule draws per token")
    print("ICC = share of single-measurement variance that is stable across re-drawn later schedules "
          "(upper bound on attainable R^2)\n")
    print(f"{'loop':<6}{'remaining':>10}{'quantity':>14}{'mean (nats) [95% CI]':>36}{'ICC [95% CI]':>26}"
          f"{'r(draws) P/S':>16}{'std between/within':>22}")
    for r in loops:
        delta = torch.cat(store[r]["delta"]).numpy()
        seq = torch.cat(store[r]["seq"]).numpy()
        entry = {"n_tokens": int(delta.shape[0]), "remaining_loops": R - 1 - r, "quantities": {}}
        quantities = [("self", delta[:, :, 0])] + [(f"future@{h}", delta[:, :, 1 : h + 1].sum(2)) for h in horizons]
        for name, v in quantities:
            mean = cluster_bootstrap_mean(v.mean(1), seq)
            ic, pw = icc_oneway(v, seq, seed=args.seed), pairwise(v)
            entry["quantities"][name] = {"mean": mean, **ic, "pairwise": pw}
            print(f"{f'loop{r}':<6}{R - 1 - r:>10}{name:>14}"
                  f"{mean['mean']:>+14.5f} [{mean['ci_lo']:+.5f}, {mean['ci_hi']:+.5f}]"
                  f"{ic['icc']:>+10.3f} [{ic['ci_lo']:+.3f}, {ic['ci_hi']:+.3f}]"
                  f"{pw['pearson']:>+9.3f}/{pw['spearman']:+.3f}"
                  f"{ic['between_token_std']:>11.4f}/{ic['within_token_std']:.4f}")
        report["loops"][f"loop{r}"] = entry
        print()
    print("LIMITATIONS: random schedules only; later schedules re-drawn at the same budget; sampled tokens; "
          "one model, one seed. A high ICC does not show that the stable part is predictable from the "
          "token's state - only that it is not schedule noise.")
    out = run / "stability"
    out.mkdir(parents=True, exist_ok=True)
    (out / "stability.json").write_text(json.dumps(report, indent=2))
    print(f"wrote {out / 'stability.json'}")


if __name__ == "__main__":
    main()
