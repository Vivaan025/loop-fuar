"""Phase 4: quality versus compute for every allocation policy, at matched budgets.

    python -m fuar.evaluate --config configs/wikitext103.yaml train.out_dir=runs/wikitext103_s0

    # reportable benchmark numbers: the whole test split, sliding window
    python -m fuar.evaluate --config ... eval.max_batches=0 eval.stride=256 eval.out_dir=<run>/eval_full

Evaluates fixed-depth baselines and each policy in ``eval.policies`` at each rate in
``eval.rates`` on the same held-out sequences, and reports loss, the benchmark's own metric
(word-level perplexity or bits per character), realised block updates per token, and
multiply-accumulates per token split into block compute and the policy's own scoring cost. Each policy is compared with ``random`` and ``entropy`` at the same rate with
a paired sequence-level bootstrap. Oracle policies (``oracle_total`` etc.) are supported but
run on ``eval.oracle_batches`` batches only.

Output: ``<eval_dir>/results.json`` and ``per_sequence.npz``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .config import parse_cli
from .data import build_data
from .policies import FixedDepthPolicy, Policy, build_policy
from .stats import paired_bootstrap
from .utility import load_estimator
from .utils import (
    autocast, block_macs, environment_info, get_device, load_model, policy_macs, resolve_estimator_path,
    save_json, seed_everything,
)


@torch.no_grad()
def run_policy(model, data, policy: Policy, split: str, batch_size: int, max_batches: int, device, amp: str,
               stride: int = 0) -> dict:
    """Evaluate one policy. ``loss`` is nats per model token over the scored positions;
    ``word_ppl`` / ``bpc`` convert it to the benchmark's unit using the split's token/unit ratio."""
    sums, counts, updates, macs, weights = [], [], [], [], []
    for batch in data.eval_batches(split, batch_size, max_batches, stride):
        batch = batch.to(device)
        with autocast(device, amp):
            out = model(batch.x, batch.y, controller=policy)
        score = torch.ones_like(batch.y, dtype=torch.bool) if batch.score is None else batch.score
        sums.append((out.token_loss.double() * score).sum(1).cpu().numpy())
        counts.append(score.sum(1).double().cpu().numpy())
        updates.append(float(out.masks.float().sum(1).mean()))
        macs.append(block_macs(model.cfg, out.masks))
        weights.append(batch.x.shape[0])
    sums, counts = np.concatenate(sums), np.concatenate(counts)
    loss = float(sums.sum() / counts.sum())
    res = {
        "loss": loss,
        "token_ppl": float(np.exp(loss)),
        "updates_per_token": float(np.average(updates, weights=weights)),
        "block_macs_per_token": float(np.average(macs, weights=weights)),
        "policy_macs_per_token": policy_macs(model.cfg, policy.macs_per_token),
        "n_sequences": int(sums.size),
        "n_tokens_scored": int(counts.sum()),
        # Per-sequence contributions whose mean is exactly `loss` (for paired bootstraps).
        "seq_loss": sums / counts.mean(),
    }
    res["total_macs_per_token"] = res["block_macs_per_token"] + res["policy_macs_per_token"]
    nats_per_unit = loss * data.tokens_per_unit(split)
    if data.unit == "word":
        res["word_ppl"] = float(np.exp(nats_per_unit))
    elif data.unit == "char":
        res["bpc"] = float(nats_per_unit / np.log(2))
    return res


def headline(res: dict) -> str:
    if "word_ppl" in res:
        return f"word ppl {res['word_ppl']:.2f}"
    if "bpc" in res:
        return f"bpc {res['bpc']:.4f}"
    return f"token ppl {res['token_ppl']:.2f}"


def calibrate(model, data, policy: Policy, batch_size: int, n_batches: int, device, amp: str) -> None:
    policy.selector.start_calibration()
    with torch.no_grad():
        for batch in data.eval_batches("val", batch_size, n_batches):
            batch = batch.to(device)
            with autocast(device, amp):
                model(batch.x, batch.y, controller=policy)
    policy.selector.finish_calibration()


def main() -> None:
    cfg = parse_cli(__doc__)
    ec = cfg.eval
    device = get_device()
    seed_everything(ec.seed)
    model, mcfg, _ = load_model(cfg.ckpt_path(ec.ckpt), device)
    data = build_data(mcfg.data)
    amp = cfg.train.amp
    est_path = resolve_estimator_path(cfg)
    estimator = load_estimator(est_path, device) if est_path else None
    R, m0 = mcfg.model.max_loops, mcfg.model.min_loops

    results, per_seq = [], {}

    def record(name: str, rate, res: dict) -> None:
        per_seq[f"{name}@{rate}"] = res.pop("seq_loss")
        results.append({"policy": name, "rate": rate, **res})
        print(f"[eval] {name:>14} rate={rate!s:<6} loss {res['loss']:.4f} | {headline(res)} | "
              f"updates/token {res['updates_per_token']:.2f} | MACs/token {res['total_macs_per_token'] / 1e6:.2f}M")

    for depth in range(m0, R + 1):  # fixed-depth frontier
        record(f"fixed{depth}", None, run_policy(model, data, FixedDepthPolicy(depth), ec.split, ec.batch_size, ec.max_batches, device, amp, ec.stride))

    for name in ec.policies:
        if name in ("self", "future", "fuar", "utility") and estimator is None:
            print(f"[eval] skipping '{name}': no utility estimator found (run fuar.train_utility)")
            continue
        oracle = name.startswith("oracle")
        for rate in ec.rates:
            policy = build_policy(cfg.policy, name=name, rate=float(rate), selection=ec.selection, estimator=estimator, device=device)
            if ec.selection == "threshold":
                if policy.needs_targets:
                    policy.selector.mode = "topk"  # an oracle is not causal anyway
                else:
                    calibrate(model, data, policy, ec.batch_size, ec.calib_batches, device, amp)
            n_batches = ec.max_batches
            if oracle:
                n_batches = min(ec.max_batches, ec.oracle_batches) if ec.max_batches else ec.oracle_batches
            record(policy.name, float(rate), run_policy(model, data, policy, ec.split, ec.batch_size, n_batches, device, amp, ec.stride))

    comparisons = []
    for row in results:
        if row["rate"] is None or row["policy"] in ("random", "entropy"):
            continue
        a = per_seq[f"{row['policy']}@{row['rate']}"]
        for ref in ("random", "entropy"):
            b = per_seq.get(f"{ref}@{row['rate']}")
            if b is None:
                continue
            n = min(a.size, b.size)  # oracle runs use a prefix of the same sequences
            comparisons.append({"policy": row["policy"], "reference": ref, "rate": row["rate"],
                                "loss_diff": paired_bootstrap(a[:n], b[:n], ec.n_boot, ec.seed)})
    for c in comparisons:
        d = c["loss_diff"]
        print(f"[eval] {c['policy']} - {c['reference']} @ rate {c['rate']}: {d['mean']:+.4f} "
              f"[{d['ci_lo']:+.4f}, {d['ci_hi']:+.4f}] p={d['p_value']:.4f}")

    out_dir = Path(cfg.eval_dir())
    save_json({"config": cfg.to_dict(), "env": environment_info(), "checkpoint": cfg.ckpt_path(ec.ckpt),
               "split": ec.split, "selection": ec.selection, "stride": ec.stride, "data_meta": data.meta,
               "results": results, "comparisons": comparisons},
              out_dir / "results.json")
    np.savez(out_dir / "per_sequence.npz", **per_seq)
    print(f"[eval] wrote {out_dir / 'results.json'}")


if __name__ == "__main__":
    main()
