"""Stage 3: train the self-value and future-value estimators on counterfactual targets.

    python -m fuar.train_utility --config configs/wikitext103.yaml train.out_dir=runs/wikitext103_s0

Each head regresses its measured value (Huber loss, targets in units of their training std).
The future head is trained only on non-final loops: in the final loop the target is exactly
zero by construction and the policy never queries the head there.

Reported on held-out sequences, per head: Pearson / Spearman correlation, R^2, mean absolute error, top-20% overlap
with the true ranking, and the fraction of achievable value captured by selecting the predicted
top 20% - next to the same numbers for the entropy (difficulty) heuristic.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import parse_cli
from .counterfactual import load_shards, utility_targets
from .stats import captured_fraction, pearson, spearman, topk_overlap
from .utility import UtilityEstimator, UtilityHead, save_estimator
from .utils import get_device, save_json, seed_everything


def ranking_metrics(score: np.ndarray, value: np.ndarray) -> dict:
    return {
        "pearson": pearson(score, value),
        "spearman": spearman(score, value),
        "top20_overlap": topk_overlap(score, value, 0.2),
        "captured_top20": captured_fraction(score, value, 0.2),
    }


def regression_metrics(pred: np.ndarray, true: np.ndarray) -> dict:
    """Calibration-sensitive metrics, next to the same errors for a constant predictor."""
    ss_res, ss_tot = ((true - pred) ** 2).sum(), ((true - true.mean()) ** 2).sum()
    return {
        "r2": float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        "mae": float(np.abs(true - pred).mean()),
        "mae_of_mean_predictor": float(np.abs(true - true.mean()).mean()),
        "mae_of_median_predictor": float(np.abs(true - np.median(true)).mean()),
        "target_mean": float(true.mean()),
        "target_std": float(true.std()),
    }


@torch.no_grad()
def predict(head: UtilityHead, d: dict, idx: torch.Tensor, device, bs: int = 8192) -> np.ndarray:
    head.eval()
    out = []
    for s in range(0, idx.numel(), bs):
        i = idx[s : s + bs]
        out.append(head(d["h"][i].to(device), d["last_delta"][i].to(device), d["loop"][i].to(device),
                        d["rate"][i].to(device)).cpu())
    return torch.cat(out).numpy().astype(np.float64)


def train_head(head: UtilityHead, tr: dict, y_tr: torch.Tensor, idx_tr: torch.Tensor, uc, device, name: str) -> None:
    scale = float(y_tr[idx_tr].std().clamp_min(1e-8))
    head.target_scale.fill_(scale)
    opt = torch.optim.AdamW(head.parameters(), lr=uc.lr, weight_decay=uc.weight_decay)
    steps_per_epoch = max(idx_tr.numel() // uc.batch_size, 1)
    total, step = uc.epochs * steps_per_epoch, 0
    gen = torch.Generator().manual_seed(uc.seed)
    for epoch in range(uc.epochs):
        head.train()
        perm = idx_tr[torch.randperm(idx_tr.numel(), generator=gen)]
        running = 0.0
        for b in range(steps_per_epoch):
            i = perm[b * uc.batch_size : (b + 1) * uc.batch_size]
            for g in opt.param_groups:
                g["lr"] = uc.lr * 0.5 * (1 + math.cos(math.pi * step / total))
            pred = head.forward_scaled(tr["h"][i].to(device), tr["last_delta"][i].to(device),
                                       tr["loop"][i].to(device), tr["rate"][i].to(device))
            loss = F.huber_loss(pred, (y_tr[i] / scale).to(device), delta=uc.huber_delta)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            running += float(loss)
            step += 1
        print(f"[utility:{name}] epoch {epoch + 1}/{uc.epochs} | huber {running / steps_per_epoch:.5f}")


def main() -> None:
    cfg = parse_cli(__doc__)
    uc = cfg.utility
    device = get_device()
    seed_everything(uc.seed)
    cf_dir = cfg.cf_dir()
    meta = json.loads(Path(cf_dir, "meta.json").read_text())
    R = meta["config"]["model"]["max_loops"]
    tr, va = load_shards(cf_dir, "train"), load_shards(cf_dir, "val")
    for d in (tr, va):
        d["loop"] = d["loop"].long()
    est = UtilityEstimator(d_model=tr["h"].shape[1], hidden=uc.hidden, max_loops=R).to(device)
    targets = {s: dict(zip(("self", "future"), utility_targets(d["delta"], uc.window, uc.gamma)))
               for s, d in (("train", tr), ("val", va))}
    report = {"n_train": int(tr["loop"].numel()), "n_val": int(va["loop"].numel()), "heads": {}}

    for name, head in (("self", est.self_head), ("future", est.future_head)):
        keep = (lambda d: torch.arange(d["loop"].numel())) if name == "self" else (
            lambda d: (d["loop"] < R - 1).nonzero().squeeze(1))
        idx_tr, idx_va = keep(tr), keep(va)
        if idx_tr.numel() == 0:
            print(f"[utility:{name}] no training samples (single extra loop); head left untrained")
            continue
        train_head(head, tr, targets["train"][name], idx_tr, uc, device, name)
        pred = predict(head, va, idx_va, device)
        true = targets["val"][name][idx_va].numpy().astype(np.float64)
        entry = {"overall": {**ranking_metrics(pred, true), **regression_metrics(pred, true)},
                 "entropy_baseline": ranking_metrics(va["entropy"][idx_va].numpy().astype(np.float64), true),
                 "by_loop": {}}
        loops = va["loop"][idx_va].numpy()
        for r in sorted(set(loops.tolist())):
            m = loops == r
            entry["by_loop"][f"loop{r}"] = {**ranking_metrics(pred[m], true[m]), **regression_metrics(pred[m], true[m]),
                                            "entropy_spearman": spearman(va["entropy"][idx_va].numpy().astype(np.float64)[m], true[m])}
            b = entry["by_loop"][f"loop{r}"]
            print(f"[utility:{name}] loop{r}: pearson {b['pearson']:+.3f} | spearman {b['spearman']:+.3f} | "
                  f"R2 {b['r2']:+.3f} | MAE {b['mae']:.5f} (constant {b['mae_of_median_predictor']:.5f})")
        report["heads"][name] = entry
        o, e = entry["overall"], entry["entropy_baseline"]
        print(f"[utility:{name}] val: spearman {o['spearman']:.3f} (entropy {e['spearman']:.3f}) | "
              f"R2 {o['r2']:.3f} | captured@20% {o['captured_top20']:.1%} (entropy {e['captured_top20']:.1%})")

    out_dir = Path(cfg.utility_dir())
    out_dir.mkdir(parents=True, exist_ok=True)
    save_estimator(est, str(out_dir / "utility.pt"), {"config": cfg.to_dict()})
    save_json(report, out_dir / "metrics.json")
    print(f"[utility] saved {out_dir / 'utility.pt'}")


if __name__ == "__main__":
    main()
