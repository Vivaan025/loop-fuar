"""Phase 1 analysis: does refining an earlier token help future predictions?

    python -m fuar.analyze --config configs/wikitext103.yaml train.out_dir=runs/wikitext103_s0

Reads the validation-split counterfactuals and writes ``<cf_dir>/analysis.json`` and a readable
``analysis.md`` (plus ``analysis.png`` when matplotlib is available). It answers, per loop:

1. Existence   - is the mean future-value > 0, beyond sampling error (sequence-level bootstrap)
                 and beyond the numerical noise floor?
2. Reach       - how does the benefit decay with distance to the refined token?
3. Novelty     - is future-value *different information* from self-value and from difficulty?
                 If the rankings coincide, a self-value or entropy router would already capture
                 it and future-awareness would be redundant.
4. Sparsity    - is future-value concentrated in few tokens (which is what makes allocation
                 worthwhile)?
5. Independence- do single-token values add up when several tokens are refined together
                 (the assumption behind Top-K selection)?
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .config import parse_cli
from .counterfactual import joint_vs_single, load_shards, utility_targets
from .data import build_data
from .policies import sample_random_masks
from .stats import captured_fraction, cluster_bootstrap_mean, pearson, spearman, topk_overlap
from .utils import get_device, load_model, save_json


def additivity(cfg, device, n_batches: int = 4, set_size: int = 8, n_sets: int = 4) -> dict:
    """Joint vs. summed single-token loss reductions for random token sets, per loop."""
    model, mcfg, _ = load_model(cfg.ckpt_path(cfg.collect.ckpt), device)
    data = build_data(mcfg.data)
    R, m0 = mcfg.model.max_loops, mcfg.model.min_loops
    gen = torch.Generator().manual_seed(0)
    res = {}
    for r in range(m0, R):
        joint, add = [], []
        for i, batch in enumerate(data.eval_batches("val", cfg.collect.batch_size, n_batches)):
            batch = batch.to(device)
            B, T = batch.x.shape
            masks = sample_random_masks(B, T, R, m0, 0.5, device, gen)
            j, a = joint_vs_single(model, batch.x, batch.y, masks, r, set_size, n_sets, gen)
            joint.append(j.flatten().numpy())
            add.append(a.flatten().numpy())
        joint, add = np.concatenate(joint), np.concatenate(add)
        res[f"loop{r}"] = {
            "set_size": set_size,
            "n_sets": int(joint.size),
            "mean_joint": float(joint.mean()),
            "mean_sum_of_singles": float(add.mean()),
            "ratio_joint_over_sum": float(joint.mean() / add.mean()) if add.mean() != 0 else float("nan"),
            "pearson": pearson(joint, add),
        }
    return res


def main() -> None:
    cfg = parse_cli(__doc__)
    cf_dir = Path(cfg.cf_dir())
    d = load_shards(str(cf_dir), "val")
    self_v, fut_v = utility_targets(d["delta"], cfg.utility.window, cfg.utility.gamma)
    self_v, fut_v = self_v.numpy().astype(np.float64), fut_v.numpy().astype(np.float64)
    delta = d["delta"].numpy().astype(np.float64)
    loop, seq = d["loop"].numpy(), d["seq"].numpy()
    entropy, base_loss = d["entropy"].numpy(), d["base_loss"].numpy()
    noise = {}
    meta_path = cf_dir / "meta.json"
    if meta_path.exists():
        import json

        noise = json.loads(meta_path.read_text())["splits"].get("val", {})
    R = int(loop.max()) + 1
    report: dict = {"n_samples": int(loop.size), "window": int(delta.shape[1] - 1), "noise_floor": noise, "loops": {}}

    for r in sorted(set(loop.tolist())):
        m = loop == r
        s, f, c = self_v[m], fut_v[m], seq[m]
        total = s + f
        entry = {
            "n": int(m.sum()),
            "self": cluster_bootstrap_mean(s, c),
            "future": cluster_bootstrap_mean(f, c),
            "frac_self_positive": float((s > 0).mean()),
            "frac_future_positive": float((f > 0).mean()),
            "future_share_of_total": float(f.mean() / total.mean()) if total.mean() != 0 else float("nan"),
            "delta_by_offset": delta[m].mean(0).tolist(),
        }
        if r < R - 1:  # future-value is structurally zero in the final loop
            pos = np.clip(f, 0, None)
            order = np.sort(pos)[::-1]
            k10 = max(int(0.1 * order.size), 1)
            entry["novelty"] = {
                "spearman_self_future": spearman(s, f),
                "spearman_entropy_future": spearman(entropy[m], f),
                "spearman_baseloss_future": spearman(base_loss[m], f),
                "spearman_entropy_self": spearman(entropy[m], s),
                "top20_overlap_self_future": topk_overlap(s, f, 0.2),
                "top20_overlap_entropy_future": topk_overlap(entropy[m], f, 0.2),
                # How much of the achievable *total* value does each cheap ranking capture?
                "captured_total_by_self_top20": captured_fraction(s, total, 0.2),
                "captured_total_by_entropy_top20": captured_fraction(entropy[m], total, 0.2),
                "captured_total_by_future_top20": captured_fraction(f, total, 0.2),
            }
            entry["sparsity"] = {
                "top10pct_share_of_positive_future": float(order[:k10].sum() / order.sum()) if order.sum() > 0 else float("nan"),
            }
        report["loops"][f"loop{r}"] = entry

    try:
        report["additivity"] = additivity(cfg, get_device())
    except FileNotFoundError as e:
        report["additivity"] = {"skipped": str(e)}
    save_json(report, cf_dir / "analysis.json")

    # ------------------------------------------------------------------ markdown summary
    lines = ["# Phase 1: counterfactual value of one extra loop", ""]
    lines.append(f"{report['n_samples']:,} counterfactuals (validation split), future window = {report['window']} tokens. "
                 "Values are loss reductions in nats; intervals are 95% sequence-level bootstrap CIs.")
    if noise:
        lines.append(f"\nNumerical noise floor (no-op counterfactuals): max |delta| = {noise.get('null_abs_max', float('nan')):.2e}, "
                     f"mean = {noise.get('null_abs_mean', float('nan')):.2e}.")
    lines += ["", "| loop | n | self-value | future-value | p(future=0) | future>0 | future share |", "|---|---|---|---|---|---|---|"]
    for name, e in report["loops"].items():
        s, f = e["self"], e["future"]
        lines.append(
            f"| {name} | {e['n']:,} | {s['mean']:.5f} [{s['ci_lo']:.5f}, {s['ci_hi']:.5f}] | "
            f"{f['mean']:.5f} [{f['ci_lo']:.5f}, {f['ci_hi']:.5f}] | {f['p_value']:.4f} | "
            f"{e['frac_future_positive']:.1%} | {e['future_share_of_total']:.1%} |"
        )
    lines += ["", "## Is future-value new information?", "",
              "| loop | rho(self, future) | rho(entropy, future) | top-20% overlap self/future | total value captured by top-20%: self / entropy / future |",
              "|---|---|---|---|---|"]
    for name, e in report["loops"].items():
        if "novelty" in e:
            n = e["novelty"]
            lines.append(
                f"| {name} | {n['spearman_self_future']:.3f} | {n['spearman_entropy_future']:.3f} | "
                f"{n['top20_overlap_self_future']:.1%} (chance 20%) | {n['captured_total_by_self_top20']:.1%} / "
                f"{n['captured_total_by_entropy_top20']:.1%} / {n['captured_total_by_future_top20']:.1%} |"
            )
    if "skipped" not in report["additivity"]:
        lines += ["", "## Do single-token values add up?", "",
                  "| loop | set size | joint reduction | sum of singles | joint / sum | Pearson |", "|---|---|---|---|---|---|"]
        for name, a in report["additivity"].items():
            lines.append(f"| {name} | {a['set_size']} | {a['mean_joint']:.5f} | {a['mean_sum_of_singles']:.5f} | "
                         f"{a['ratio_joint_over_sum']:.3f} | {a['pearson']:.3f} |")
    (cf_dir / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 3.5))
        for name, e in report["loops"].items():
            ax.plot(range(len(e["delta_by_offset"])), e["delta_by_offset"], label=name)
        ax.axhline(0, color="gray", lw=0.8)
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xlabel("distance from the refined token (0 = itself)")
        ax.set_ylabel("mean loss reduction (nats)")
        ax.set_title("Reach of one extra loop")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(cf_dir / "analysis.png", dpi=160)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
