"""Train the looped Transformer language model (Stage 1 and Stage 4).

    python -m fuar.train --config configs/wikitext103.yaml train.out_dir=runs/wikitext103_s0 train.seed=0

``train.schedule`` selects how the extra loops are allocated during training:

* ``full``    conventional looped Transformer: every token, every loop.
* ``random``  random token subsets at a random budget per sequence. This gives one
              policy-agnostic backbone that is in-distribution for *any* allocation, so all
              policies can be compared on identical weights and counterfactual measurements
              are not confounded by the model never having seen partial refinement.
* ``policy``  allocation by ``policy`` (e.g. the trained FUAR estimator) at a random budget;
              use with ``train.init_from`` to fine-tune a backbone under a specific policy.

Interrupted runs resume from ``<out_dir>/last.pt`` automatically.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import torch

from .config import Config, parse_cli
from .data import build_data
from .model import LoopedTransformer
from .policies import build_policy, sample_random_masks
from .utils import (
    JsonlLogger, atomic_torch_save, autocast, block_macs, environment_info, get_device, save_json, seed_everything,
)


def lr_at(step: int, cfg) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / max(cfg.max_steps - cfg.warmup_steps, 1)
    cosine = 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
    return cfg.lr * (cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * cosine)


def make_optimizer(model: torch.nn.Module, cfg) -> torch.optim.Optimizer:
    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    groups = [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=cfg.lr, betas=(cfg.beta1, cfg.beta2), fused=torch.cuda.is_available())


def training_compute(cfg: Config, steps: int) -> dict:
    """Analytic compute of a training run, in multiply-accumulates (1 MAC = 2 FLOPs).

    ``executed``: what the dense masked path really computes - the block is evaluated on every
    token in every loop and the schedule only decides which results are kept.
    ``scheduled``: the block updates the schedule keeps (what a sparse implementation would pay).
    Both are forward-pass counts; a training step costs roughly three forward passes.
    """
    mc, tc, T = cfg.model, cfg.train, cfg.data.seq_len
    R, m0 = mc.max_loops, mc.min_loops
    one_loop = block_macs(mc, torch.ones(1, 1, T, dtype=torch.bool))
    readout = mc.d_model * mc.vocab_size
    mean_rate = 1.0 if tc.schedule == "full" else tc.p_full + (1 - tc.p_full) * 0.5 * (tc.rate_min + tc.rate_max)
    updates = m0 + mean_rate * (R - m0)
    tokens = steps * tc.grad_accum * tc.batch_size * T
    executed, scheduled = R * one_loop + readout, updates * one_loop + readout
    return {
        "tokens_processed": tokens,
        "block_applications_per_token_executed": R,
        "block_applications_per_token_scheduled": updates,
        "forward_macs_per_token_executed": executed,
        "forward_macs_per_token_scheduled": scheduled,
        "total_forward_macs_executed": executed * tokens,
        "total_forward_macs_scheduled": scheduled * tokens,
        "approx_training_flops_executed": 2 * 3 * executed * tokens,
    }


def sample_rates(B: int, cfg, gen: torch.Generator) -> torch.Tensor:
    rates = cfg.rate_min + (cfg.rate_max - cfg.rate_min) * torch.rand(B, generator=gen)
    full = torch.rand(B, generator=gen) < cfg.p_full
    return torch.where(full, torch.ones(B), rates)


@torch.no_grad()
def quick_eval(model: LoopedTransformer, data, cfg: Config, device: torch.device) -> dict:
    """Validation loss at every fixed depth and under random allocation at half budget."""
    model.eval()
    R, m0 = model.R, model.cfg.min_loops
    sums: dict[str, float] = {}
    n = 0
    gen = torch.Generator().manual_seed(1234)
    for batch in data.eval_batches("val", cfg.train.batch_size, cfg.train.eval_batches):
        batch = batch.to(device)
        B, T = batch.x.shape
        schedules = {}
        for depth in range(m0, R + 1):
            masks = torch.zeros(B, R, T, dtype=torch.bool, device=device)
            masks[:, :depth] = True
            schedules[f"val_loss_depth{depth}"] = masks
        schedules["val_loss_random0.5"] = sample_random_masks(B, T, R, m0, 0.5, device, gen)
        for name, masks in schedules.items():
            with autocast(device, cfg.train.amp):
                out = model(batch.x, batch.y, masks=masks)
            sums[name] = sums.get(name, 0.0) + float(out.loss)
        n += 1
    model.train()
    return {k: v / max(n, 1) for k, v in sums.items()}


def main() -> None:
    cfg = parse_cli(__doc__)
    tc = cfg.train
    device = get_device()
    seed_everything(tc.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    data = build_data(cfg.data)
    if cfg.model.vocab_size != data.vocab_size:
        print(f"[train] setting model.vocab_size = {data.vocab_size} (from the dataset)")
        cfg.model.vocab_size = data.vocab_size

    out_dir = Path(tc.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = LoopedTransformer(cfg.model).to(device)
    opt = make_optimizer(model, tc)
    step, best, elapsed, peak_mem = 0, float("inf"), 0.0, 0.0
    last = out_dir / "last.pt"
    if tc.resume and last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        step, best = ck["step"], ck.get("best", best)
        elapsed, peak_mem = ck.get("elapsed_s", 0.0), ck.get("peak_mem_mb", 0.0)
        print(f"[train] resumed from {last} at step {step}")
    elif tc.init_from:
        ck = torch.load(tc.init_from, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        print(f"[train] initialised weights from {tc.init_from}")
    save_json({"config": cfg.to_dict(), "env": environment_info()}, out_dir / "config.json")
    log = JsonlLogger(out_dir / "log.jsonl")
    print(
        f"[train] {model.num_params():,} params ({model.num_params(True):,} non-embedding) | "
        f"device={device} schedule={tc.schedule} out={out_dir}"
    )

    policy = None
    if tc.schedule == "policy":
        policy = build_policy(cfg.policy, selection="topk", device=device)
        print(f"[train] allocating extra loops with policy '{policy.name}'")

    def checkpoint(name: str) -> None:
        atomic_torch_save(
            {"model": model.state_dict(), "optimizer": opt.state_dict(), "step": step, "best": best,
             "elapsed_s": wall(), "peak_mem_mb": peak(), "config": cfg.to_dict()},
            out_dir / name,
        )

    R, m0 = cfg.model.max_loops, cfg.model.min_loops
    model.train()
    t_start = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def wall() -> float:  # training wall-clock in seconds, cumulative across resumed runs
        return elapsed + time.time() - t_start

    def peak() -> float:  # peak GPU memory allocated by PyTorch, MB
        now = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0.0
        return max(peak_mem, now)

    t0, tokens_seen, running = time.time(), 0, 0.0
    while step < tc.max_steps:
        # Data order depends only on (seed, step), so a resumed run sees the same batches.
        gen = torch.Generator().manual_seed(tc.seed * 1_000_003 + step)
        lr = lr_at(step, tc)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        for _ in range(tc.grad_accum):
            batch = data.train_batch(tc.batch_size, gen).to(device)
            B, T = batch.x.shape
            masks, controller = None, None
            if tc.schedule == "random":
                masks = sample_random_masks(B, T, R, m0, sample_rates(B, tc, gen), device, gen)
            elif tc.schedule == "policy":
                policy.selector.rate = sample_rates(B, tc, gen).to(device)
                controller = policy
            with autocast(device, tc.amp):
                out = model(batch.x, batch.y, masks=masks, controller=controller)
            (out.loss / tc.grad_accum).backward()
            running += float(out.loss) / tc.grad_accum
            tokens_seen += B * T
        if tc.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
        opt.step()
        step += 1

        if not math.isfinite(running):
            raise RuntimeError(f"non-finite training loss at step {step}")
        if step % tc.log_interval == 0:
            dt = time.time() - t0
            loss = running / tc.log_interval
            print(f"step {step:>7} | loss {loss:.4f} | lr {lr:.2e} | {tokens_seen / dt:,.0f} tok/s | "
                  f"{peak():,.0f} MB peak | {wall() / 60:.1f} min")
            log.log(step=step, train_loss=loss, lr=lr, tokens_per_s=tokens_seen / dt, peak_mem_mb=peak(),
                    elapsed_s=wall())
            t0, tokens_seen, running = time.time(), 0, 0.0
        if step % tc.eval_interval == 0 or step == tc.max_steps:
            metrics = quick_eval(model, data, cfg, device)
            print(f"step {step:>7} | " + " | ".join(f"{k} {v:.4f}" for k, v in metrics.items()))
            log.log(step=step, **metrics)
            key = "val_loss_random0.5" if tc.schedule != "full" else f"val_loss_depth{R}"
            if metrics[key] < best:
                best = metrics[key]
                checkpoint("best.pt")
        if step % tc.ckpt_interval == 0 or step == tc.max_steps:
            checkpoint("last.pt")
    summary = {"steps": step, "wall_clock_s": wall(), "peak_mem_mb": peak(), "best_val_loss": best,
               "mean_tokens_per_s": step * tc.grad_accum * tc.batch_size * cfg.data.seq_len / max(wall(), 1e-9),
               "note": "wall_clock_s includes periodic validation and checkpointing; it is only "
                       "complete for runs started with this version of the code",
               **training_compute(cfg, step)}
    save_json(summary, out_dir / "train_summary.json")
    print(f"[train] done. best validation loss {best:.4f} | {wall() / 60:.1f} min | {peak():,.0f} MB peak | "
          f"~{summary['approx_training_flops_executed']:.2e} training FLOPs")


if __name__ == "__main__":
    main()
