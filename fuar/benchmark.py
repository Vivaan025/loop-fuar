"""Wall-clock benchmark: does selective refinement actually run faster on the GPU?

    python -m fuar.benchmark --config configs/wikitext103.yaml train.out_dir=runs/wt_s0

Times the hidden-state computation (embedding -> final state; the vocabulary readout is identical
for every method and excluded) for the dense full-depth model and for the sparse execution path
at each budget, with random selection (pure execution cost) and, when an estimator is available,
with the FUAR policy (execution + scoring cost). Reports median latency, tokens/s, peak memory
and the analytic MAC count, so theoretical and realised savings can be compared directly.

Inputs are a batch of real test-set text. Uses the trained checkpoint when present, otherwise a
randomly initialised model of the configured size (latency does not depend on weight values).
"""

from __future__ import annotations

import statistics
import time
from pathlib import Path

import torch

from .config import parse_cli
from .data import build_data
from .model import LoopedTransformer
from .policies import build_policy, sample_random_masks
from .utility import load_estimator
from .utils import autocast, block_macs, cuda_sync, environment_info, get_device, load_model, policy_macs, resolve_estimator_path, save_json


def time_fn(fn, device, warmup: int = 5, iters: int = 30) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(iters):
        cuda_sync(device)
        t = time.perf_counter()
        fn()
        cuda_sync(device)
        times.append(time.perf_counter() - t)
    mem = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else float("nan")
    return statistics.median(times) * 1e3, mem


def main() -> None:
    cfg = parse_cli(__doc__)
    device = get_device()
    ckpt = cfg.ckpt_path(cfg.eval.ckpt)
    if Path(ckpt).exists():
        model, mcfg, _ = load_model(ckpt, device)
        cfg.model, cfg.data = mcfg.model, mcfg.data
    else:
        print("[bench] no checkpoint found; using a randomly initialised model")
        model = LoopedTransformer(cfg.model).to(device).eval()
    est_path = resolve_estimator_path(cfg)
    estimator = load_estimator(est_path, device) if est_path else None
    B, T = cfg.eval.batch_size, cfg.data.seq_len
    R, m0 = cfg.model.max_loops, cfg.model.min_loops
    gen = torch.Generator().manual_seed(0)
    x = next(build_data(cfg.data).eval_batches("test", B, 1)).x.to(device)  # real test-set text
    amp = cfg.train.amp
    rows = []

    def bench(name: str, rate, fn, masks_fn, policy_cost: float = 0.0) -> None:
        with torch.no_grad(), autocast(device, amp):
            ms, mem = time_fn(fn, device)
            masks = masks_fn()
        macs = block_macs(cfg.model, masks) + policy_macs(cfg.model, policy_cost)
        rows.append({"method": name, "rate": rate, "latency_ms": ms, "tokens_per_s": B * T / (ms / 1e3),
                     "peak_mem_mb": mem, "macs_per_token": macs})
        print(f"[bench] {name:>22} rate={rate!s:<6} {ms:8.2f} ms | {B * T / (ms / 1e3):>12,.0f} tok/s | "
              f"{mem:8.0f} MB | {macs / 1e6:6.2f}M MACs/token")

    full = torch.ones(B, R, T, dtype=torch.bool, device=device)
    bench("dense full depth", None, lambda: model(x), lambda: full)
    for rate in cfg.eval.rates:
        masks = sample_random_masks(B, T, R, m0, float(rate), device, gen)
        bench("dense masked (random)", rate, lambda: model(x, masks=masks), lambda: masks)
        bench("sparse (random)", rate, lambda: model.forward_sparse(x, masks=masks), lambda: masks)
        if estimator is not None:
            pol = build_policy(cfg.policy, name="fuar", rate=float(rate), selection="topk", estimator=estimator, device=device)
            bench("sparse (fuar)", rate, lambda: model.forward_sparse(x, controller=pol),
                  lambda: model.forward_sparse(x, controller=pol).masks, pol.macs_per_token)

    base = rows[0]["latency_ms"]
    for r in rows:
        r["speedup_vs_dense_full"] = base / r["latency_ms"]
    out = Path(cfg.eval_dir()) / "latency.json"
    save_json({"env": environment_info(), "batch_size": B, "seq_len": T, "rows": rows}, out)
    print(f"[bench] wrote {out}")


if __name__ == "__main__":
    main()
