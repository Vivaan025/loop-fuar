"""Read-only audit: is future utility a useful allocation signal?

    PYTHONPATH=. python scripts/audit_future_utility.py runs/enwik8_s0
    PYTHONPATH=. python scripts/audit_future_utility.py runs/enwik8_L8_s0 --budgets 0.0536,0.1071,0.2143,0.3214,0.4286
    PYTHONPATH=. python scripts/audit_future_utility.py <run> --window 16 --utility <run>/utility_w16/utility.pt

``--budgets``  selection fractions per extra loop (default 12.5/25/50/75%). Per-sequence Top-K can
               only realise multiples of 1/samples_per_loop; the realised fraction is printed and
               budgets that round to zero picks are shown as n/a (use the pooled table for those).
``--window``   future horizon in tokens used for the measured future-value (default: all recorded).
``--utility``  utility heads to audit (default ``<run>/utility/utility.pt``).

Uses only artifacts that already exist in the run directory (validation counterfactuals, the
trained utility heads, saved per-sequence evaluation losses). It trains nothing, needs no GPU and
changes nothing except writing ``<run>/audit/{audit.json, future_by_offset.png}``.

Sections
  A  Top-K routing on measured utilities: every ranking rule is given the same budget and scored by
     the mean *measured* self + future utility of the tokens it selects.
  B  Gain of predicted self+future routing over predicted self-only routing, with sequence-level
     bootstrap confidence intervals (and the same for the measured/oracle rankings = the ceiling).
  C  Deployed comparison: paired sequence-level test of fuar vs self on the saved evaluation losses.
  D  What the future head is actually predicting: correlations with measured targets and covariates.
  E  Future-value by distance from the refined token, with cumulative shares.

Limitations (also printed): rankings are over the sampled counterfactual tokens (a few per
sequence and loop), measured under *random* base schedules with later schedules held fixed; the
"measured" rankings use the true next tokens and are oracles, not achievable policies.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fuar.counterfactual import load_shards, utility_targets
from fuar.stats import cluster_bootstrap_mean, paired_bootstrap, pearson, spearman
from fuar.utility import load_estimator

DEFAULT_BUDGETS = "0.125,0.25,0.5,0.75"
HORIZONS = (4, 16, 32, 64, 128)


def pick_top(score: np.ndarray, group: np.ndarray, frac: float, per_sequence: bool) -> np.ndarray:
    """Boolean selection of the top ``frac`` by ``score``: within each sequence, or pooled."""
    n = score.size
    if not per_sequence:
        sel = np.zeros(n, dtype=bool)
        sel[np.argsort(-score, kind="stable")[: max(int(round(frac * n)), 1)]] = True
        return sel
    order = np.lexsort((-score, group))  # by sequence, best score first
    g = group[order]
    start = np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1]
    size = np.diff(np.r_[start, n])
    rank = np.arange(n) - np.repeat(start, size)
    k = np.repeat(np.round(frac * size).astype(int), size)
    sel = np.zeros(n, dtype=bool)
    sel[order] = rank < k
    return sel


def fmt_ci(res: dict, scale: float = 1.0) -> str:
    return f"{res['mean'] * scale:+.5f} [{res['ci_lo'] * scale:+.5f}, {res['ci_hi'] * scale:+.5f}] p={res['p_value']:.4f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--budgets", default=DEFAULT_BUDGETS)
    ap.add_argument("--window", type=int, default=0)
    ap.add_argument("--utility", default="")
    args = ap.parse_args()
    BUDGETS = tuple(float(b) for b in args.budgets.split(","))
    run = Path(args.run)
    out_dir = run / ("audit" if not args.window else f"audit_w{args.window}")
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((run / "cf" / "meta.json").read_text())
    R = meta["config"]["model"]["max_loops"]
    d = load_shards(str(run / "cf"), "val")
    est = load_estimator(args.utility or str(run / "utility" / "utility.pt"))
    delta = d["delta"].double().numpy()
    W = delta.shape[1] - 1
    if args.window:
        W = min(args.window, W)
        delta = delta[:, : W + 1]
    s_true, f_true = (t.double().numpy() for t in utility_targets(d["delta"], W))
    loop_t = d["loop"].long()
    with torch.no_grad():
        preds = []
        for head in (est.self_head, est.future_head):
            chunks = [head(d["h"][i : i + 8192].float(), d["last_delta"][i : i + 8192].float(), loop_t[i : i + 8192],
                           d["rate"][i : i + 8192]) for i in range(0, loop_t.numel(), 8192)]
            preds.append(torch.cat(chunks).double().numpy())
    s_hat, f_hat_raw = preds
    loop, seq = loop_t.numpy(), d["seq"].numpy()
    final = loop >= R - 1
    f_hat = np.where(final, 0.0, f_hat_raw)  # the policy never queries the future head in the final loop
    total = s_true + f_true
    ent, base_loss = d["entropy"].double().numpy(), d["base_loss"].double().numpy()
    rate, pos, selected = d["rate"].double().numpy(), d["pos"].double().numpy(), d["selected"].double().numpy()
    norm_h = d["h"].float().norm(dim=1).double().numpy()
    norm_d = d["last_delta"].float().norm(dim=1).double().numpy()
    loops = sorted(set(loop.tolist()))
    report: dict = {"run": str(run), "max_loops": R, "window": W, "n": int(loop.size),
                    "noise_floor": meta["splits"].get("val", {}), "topk": {}, "gain": {}, "deployed": {},
                    "future_head": {}, "offset": {}}

    print(f"run {run} | {loop.size:,} validation counterfactuals | max_loops={R} | future horizon={W} tokens")
    print("LIMITATIONS: sampled tokens only; random base schedules with later schedules held fixed; "
          "'measured' rankings are label-dependent oracles; one model, one seed.\n")

    rankings = {
        "random (expected)": None,
        "entropy": ent,
        "predicted self": s_hat,
        "predicted future": f_hat,
        "predicted self+future": s_hat + f_hat,
        "measured self (oracle)": s_true,
        "measured future (oracle)": f_true,
        "measured self+future (oracle)": total,
    }

    # ---------------------------------------------------------------- A + B
    for per_seq in (True, False):
        mode = "per-sequence Top-K" if per_seq else "pooled Top-K"
        print("=" * 100)
        print(f"A. {mode}: mean measured self+future utility (nats) of the selected tokens [share that is future]")
        picks: dict = {}
        scopes = [(f"loop{r}", loop == r) for r in loops] + [("all extra loops", np.ones_like(final))]
        for scope, m in scopes:
            print(f"\n{scope}  (n={int(m.sum()):,}; mean utility of all tokens {total[m].mean():.5f})")
            print(f"  {'ranking':<32}" + "".join(f"{f'top {b:.2%}':>22}" for b in BUDGETS))
            rows = {}
            for name, score in rankings.items():
                cells, vals = [], []
                for b in BUDGETS:
                    if score is None:
                        val, fut = total[m].mean(), f_true[m].mean()
                    else:
                        if scope == "all extra loops":  # selection is always made within a loop
                            sel = np.zeros(loop.size, dtype=bool)
                            for r in loops:
                                sel |= picks[(per_seq, f"loop{r}", name, b)]
                        else:
                            tie = "future" in name and "self" not in name and scope == f"loop{R - 1}"
                            sc = np.where(m, score, -np.inf)
                            if tie:  # all future scores are zero in the final loop: nothing to rank
                                sc = np.where(m, np.random.default_rng(0).random(loop.size), -np.inf)
                            sel = pick_top(sc[m], seq[m], b, per_seq)
                            full = np.zeros(loop.size, dtype=bool)
                            full[np.flatnonzero(m)] = sel
                            sel = full
                        picks[(per_seq, scope, name, b)] = sel
                        if not sel.any():  # budget rounds to zero picks per sequence
                            vals.append(float("nan"))
                            cells.append("n/a")
                            continue
                        val, fut = total[sel].mean(), f_true[sel].mean()
                    vals.append(val)
                    cells.append(f"{val:.5f} [{fut / val:5.1%}]" if val else f"{val:.5f}")
                rows[name] = vals
                print(f"  {name:<32}" + "".join(f"{c:>22}" for c in cells))
            realised = [float(picks[(per_seq, scope, "entropy", b)][m].mean()) for b in BUDGETS]
            print(f"  {'(realised selection fraction)':<32}" + "".join(f"{x:>22.1%}" for x in realised))
            report["topk"].setdefault(mode, {})[scope] = {k: dict(zip(map(str, BUDGETS), v)) for k, v in rows.items()}

        print(f"\nB. {mode}: gain in mean selected utility (nats), 95% sequence-level bootstrap CI")
        for scope, m in scopes:
            for a, b_name in (("predicted self+future", "predicted self"),
                              ("measured self+future (oracle)", "measured self (oracle)"),
                              ("predicted self", "entropy")):
                line = f"  {scope:<16} [{a}] - [{b_name}]"
                print(line)
                for b in BUDGETS:
                    sa, sb = picks[(per_seq, scope, a, b)], picks[(per_seq, scope, b_name, b)]
                    if not sa.any() or not sb.any():
                        print(f"      top {b:>5.1%}: n/a (budget rounds to zero picks per sequence)")
                        continue
                    k = max(int(sa.sum()), 1)
                    contrib = total * (sa.astype(float) - sb.astype(float)) * (int(m.sum()) / k)
                    res = cluster_bootstrap_mean(contrib[m], seq[m])
                    rel = res["mean"] / total[sb].mean() if total[sb].mean() else float("nan")
                    differ = int((sa != sb).sum() // 2)
                    print(f"      top {b:>5.1%}: {fmt_ci(res)} | relative {rel:+.2%} | {differ:,} of {k:,} picks differ")
                    report["gain"].setdefault(mode, {}).setdefault(scope, {}).setdefault(f"{a} - {b_name}", {})[str(b)] = {
                        **res, "relative": rel, "picks_differ": differ, "k": k}
        print()

    # ---------------------------------------------------------------- C
    print("=" * 100)
    print("C. Deployed routing (actual model loss, nats/token; negative = first policy better), paired by sequence")
    for sub in ("eval_val", "eval_matched_test", "eval_matched_test_threshold", "eval_full", "eval", "eval_threshold"):
        path = run / sub / "per_sequence.npz"
        if not path.exists():
            continue
        z = np.load(path)
        rates = sorted({k.split("@")[1] for k in z.files if k.startswith("fuar@")}, key=float)
        print(f"\n  {sub}  ({z[z.files[0]].size:,} sequences)")
        for a, b_name in (("fuar", "self"), ("self", "random"), ("future", "random"), ("self", "entropy")):
            for r in rates:
                if f"{a}@{r}" in z.files and f"{b_name}@{r}" in z.files:
                    res = paired_bootstrap(z[f"{a}@{r}"], z[f"{b_name}@{r}"])
                    print(f"    {a:>6} - {b_name:<7} @ rate {r:<6}: {fmt_ci(res)}")
                    report["deployed"].setdefault(sub, {})[f"{a}-{b_name}@{r}"] = res
    print()

    # ---------------------------------------------------------------- D
    print("=" * 100)
    print("D. What do the heads predict? Spearman rank correlation (Pearson in brackets), per loop")
    cov = {"measured future": f_true, "measured self": s_true, "measured self+future": total, "predicted self": s_hat,
           "entropy": ent, "own base loss": base_loss, "budget rate": rate, "position": pos,
           "|last update|": norm_d, "|state|": norm_h, "selected in base schedule": selected}
    for r in loops:
        m = loop == r
        print(f"\n  loop{r}  (n={int(m.sum()):,})")
        print(f"    targets: self mean {s_true[m].mean():+.5f} std {s_true[m].std():.5f} | future mean {f_true[m].mean():+.5f} "
              f"std {f_true[m].std():.5f} | per-sample signal/noise of future = {abs(f_true[m].mean()) / max(f_true[m].std(), 1e-12):.4f}")
        entry = {"n": int(m.sum()), "self_mean": float(s_true[m].mean()), "self_std": float(s_true[m].std()),
                 "future_mean": float(f_true[m].mean()), "future_std": float(f_true[m].std()), "corr": {}}
        heads = [("future head", f_hat_raw)] if r < R - 1 else []
        heads.append(("self head", s_hat))
        for hname, pred in heads:
            target = f_true if hname == "future head" else s_true
            z = (target[m] - target[m].mean()) / max(target[m].std(), 1e-12)
            print(f"    {hname}: prediction mean {pred[m].mean():+.5f} std {pred[m].std():.5f} | its target: "
                  f"excess kurtosis {float((z**4).mean() - 3):.1f}, |z|>3 in {float((np.abs(z) > 3).mean()):.2%} of samples")
            entry["corr"][hname] = {}
            for cname, c in cov.items():
                if cname == "predicted self" and hname == "self head":
                    continue
                sp, pe = spearman(pred[m], c[m]), pearson(pred[m], c[m])
                entry["corr"][hname][cname] = {"spearman": sp, "pearson": pe}
                print(f"        vs {cname:<26} {sp:+.3f} ({pe:+.3f})")
        print(f"    reference: measured future vs budget rate {spearman(f_true[m], rate[m]):+.3f} | "
              f"measured self vs measured future {spearman(s_true[m], f_true[m]):+.3f} | "
              f"entropy vs measured self {spearman(ent[m], s_true[m]):+.3f}")
        report["future_head"][f"loop{r}"] = entry
    print(f"\n  target scales stored in the heads (training-set std): self {float(est.self_head.target_scale):.5f}, "
          f"future {float(est.future_head.target_scale):.5f}\n")

    # ---------------------------------------------------------------- E
    print("=" * 100)
    print("E. Future-value by distance from the refined token (nats; 95% sequence-level bootstrap CI)")
    horizons = [h for h in HORIZONS if h <= W] or [W]
    curves = {}
    for r in loops:
        if r >= R - 1:
            continue
        m = loop == r
        by_off = delta[m][:, 1:].mean(0)
        curves[r] = by_off
        full = cluster_bootstrap_mean(delta[m][:, 1:].sum(1), seq[m])
        print(f"\n  loop{r}: total future-value over offsets 1..{W}: {fmt_ci(full)}")
        entry = {"by_offset": by_off.tolist(), "cumulative": {}}
        prev = 0
        for h in horizons:
            cum = cluster_bootstrap_mean(delta[m][:, 1 : h + 1].sum(1), seq[m])
            band = cluster_bootstrap_mean(delta[m][:, prev + 1 : h + 1].sum(1), seq[m])
            share = cum["mean"] / full["mean"] if full["mean"] else float("nan")
            print(f"    offsets 1..{h:<4} cumulative {cum['mean']:+.5f} [{cum['ci_lo']:+.5f}, {cum['ci_hi']:+.5f}] = {share:6.1%} of total"
                  f" | band {prev + 1}..{h}: {band['mean']:+.5f} [{band['ci_lo']:+.5f}, {band['ci_hi']:+.5f}]")
            entry["cumulative"][str(h)] = {"cumulative": cum, "share": share, "band": band}
            prev = h
        tail_lo = max(W - W // 4, 1)
        tail = cluster_bootstrap_mean(delta[m][:, tail_lo + 1 :].mean(1), seq[m])
        print(f"    mean per-offset value in the last quarter of the window ({tail_lo + 1}..{W}): {fmt_ci(tail)}"
              "   (if clearly > 0, the window truncates the effect)")
        entry["tail_per_offset"] = tail
        report["offset"][f"loop{r}"] = entry

    (out_dir / "audit.json").write_text(json.dumps(report, indent=2))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
        x = np.arange(1, W + 1)
        for r, c in curves.items():
            a1.plot(x, c, lw=0.9, label=f"loop{r}")
            a2.plot(x, np.cumsum(c), label=f"loop{r}")
        for ax, title, ylabel in ((a1, "Future-value per offset", "mean loss reduction (nats)"),
                                  (a2, "Cumulative future-value", "cumulative loss reduction (nats)")):
            ax.axhline(0, color="gray", lw=0.7)
            ax.set_xscale("log", base=2)
            ax.set_xlabel("distance from the refined token (tokens)")
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(out_dir / "future_by_offset.png", dpi=160)
        print(f"\nwrote {out_dir / 'future_by_offset.png'}")
    except ImportError:
        print("\n(matplotlib not installed: plot skipped)")
    print(f"wrote {out_dir / 'audit.json'}")


if __name__ == "__main__":
    main()
