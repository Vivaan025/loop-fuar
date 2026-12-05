"""Statistics used in the analysis: rank correlation and cluster / paired bootstrap intervals.

Tokens from the same sequence are not independent, so every interval here resamples whole
sequences (clusters), never individual tokens.
"""

from __future__ import annotations

import numpy as np


def rankdata(a: np.ndarray) -> np.ndarray:
    """Average ranks (ties share the mean rank), 1-based."""
    a = np.asarray(a)
    sorter = np.argsort(a, kind="mergesort")
    inv = np.empty_like(sorter)
    inv[sorter] = np.arange(a.size)
    a_sorted = a[sorter]
    obs = np.r_[True, a_sorted[1:] != a_sorted[:-1]]
    dense = obs.cumsum()[inv]
    count = np.r_[np.nonzero(obs)[0], a.size]
    return 0.5 * (count[dense] + count[dense - 1] + 1)


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if x.size < 2 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    return pearson(rankdata(x), rankdata(y))


def topk_overlap(a: np.ndarray, b: np.ndarray, frac: float) -> float:
    """Fraction of the top-``frac`` items under ``a`` that are also top-``frac`` under ``b``.
    Chance level is ``frac``."""
    k = max(int(round(frac * a.size)), 1)
    return float(np.intersect1d(np.argsort(-a)[:k], np.argsort(-b)[:k]).size) / k


def captured_fraction(score: np.ndarray, value: np.ndarray, frac: float) -> float:
    """Value collected by selecting the top-``frac`` items by ``score``, relative to selecting
    them by ``value`` itself (1 = as good as the oracle ranking)."""
    k = max(int(round(frac * value.size)), 1)
    best = np.sort(value)[::-1][:k].sum()
    got = value[np.argsort(-score)[:k]].sum()
    return float(got / best) if best > 0 else float("nan")


def cluster_bootstrap_mean(
    values: np.ndarray, clusters: np.ndarray, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05
) -> dict:
    """Mean of ``values`` with a percentile CI from resampling clusters, plus a two-sided
    bootstrap p-value for the null hypothesis mean == 0."""
    values = np.asarray(values, dtype=np.float64)
    _, inv = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inv, weights=values)
    counts = np.bincount(inv).astype(np.float64)
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, sums.size, size=(n_boot, sums.size))
    boot = sums[draw].sum(1) / counts[draw].sum(1)
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    p = 2 * min((boot <= 0).mean(), (boot >= 0).mean())
    return {
        "mean": float(values.mean()),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "p_value": float(min(max(p, 1.0 / n_boot), 1.0)),
        "n": int(values.size),
        "n_clusters": int(sums.size),
    }


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Mean of ``a - b`` over paired units (e.g. per-sequence losses of two policies evaluated
    on the same sequences), with a percentile CI and two-sided bootstrap p-value."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return cluster_bootstrap_mean(diff, np.arange(diff.size), n_boot, seed, alpha)
