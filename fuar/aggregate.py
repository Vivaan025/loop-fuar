"""Aggregate evaluation results across seeds into a table and a quality-vs-compute plot.

    python -m fuar.aggregate "runs/wikitext103_s*/eval/results.json" --out runs/wikitext103_summary

Each matched file is one seed. Reports mean and standard deviation across seeds for every
(policy, rate), and plots loss against total multiply-accumulates per token.
"""

from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pattern", help="glob matching results.json files, one per seed")
    ap.add_argument("--out", default="runs/summary")
    args = ap.parse_args()
    files = sorted(glob.glob(args.pattern))
    if not files:
        raise SystemExit(f"no files match {args.pattern!r}")
    cells: dict = defaultdict(lambda: defaultdict(list))
    for f in files:
        for row in json.loads(Path(f).read_text())["results"]:
            key = (row["policy"], row["rate"])
            for metric in ("loss", "updates_per_token", "total_macs_per_token", "word_ppl", "bpc"):
                if metric in row:
                    cells[key][metric].append(row[metric])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bench = next((m for m in ("word_ppl", "bpc") if any(m in v for v in cells.values())), None)
    head = "| policy | rate | seeds | loss (mean ± std) | updates/token | MACs/token (M) |" + (f" {bench} |" if bench else "")
    lines = [head, "|" + "---|" * (7 if bench else 6)]
    summary = []
    for (policy, rate), m in sorted(cells.items(), key=lambda kv: (kv[0][0], kv[0][1] or 0)):
        loss = np.array(m["loss"])
        row = {"policy": policy, "rate": rate, "n_seeds": int(loss.size), "loss_mean": float(loss.mean()),
               "loss_std": float(loss.std(ddof=1)) if loss.size > 1 else 0.0,
               "updates_per_token": float(np.mean(m["updates_per_token"])),
               "macs_per_token": float(np.mean(m["total_macs_per_token"]))}
        line = (f"| {policy} | {'-' if rate is None else rate} | {row['n_seeds']} | {row['loss_mean']:.4f} ± {row['loss_std']:.4f} | "
                f"{row['updates_per_token']:.2f} | {row['macs_per_token'] / 1e6:.2f} |")
        if bench:
            vals = np.array(m[bench])
            row[f"{bench}_mean"] = float(vals.mean())
            row[f"{bench}_std"] = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
            line += f" {row[f'{bench}_mean']:.3f} ± {row[f'{bench}_std']:.3f} |"
        summary.append(row)
        lines.append(line)
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n".join(lines))

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    groups: dict = defaultdict(list)
    for row in summary:
        groups["fixed depth" if row["policy"].startswith("fixed") else row["policy"]].append(row)
    for name, rows in groups.items():
        rows = sorted(rows, key=lambda r: r["macs_per_token"])
        ax.errorbar([r["macs_per_token"] / 1e6 for r in rows], [r["loss_mean"] for r in rows],
                    yerr=[r["loss_std"] for r in rows], marker="o", ms=4, capsize=2, label=name,
                    ls="--" if name == "fixed depth" else "-")
    ax.set_xlabel("multiply-accumulates per token (millions, incl. policy cost)")
    ax.set_ylabel("held-out loss (nats)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "quality_vs_compute.png", dpi=160)
    print(f"wrote {out / 'summary.md'} and quality_vs_compute.png")


if __name__ == "__main__":
    main()
