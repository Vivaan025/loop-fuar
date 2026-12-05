"""Stage 2 / Phase 1: generate counterfactual utility measurements.

    python -m fuar.collect --config configs/wikitext103.yaml train.out_dir=runs/wikitext103_s0

For sequences from the train and validation splits, sample base compute schedules, flip single
(loop, token) decisions and record the resulting change in the token's own loss and in the
losses of the following ``collect.future_window`` tokens (see ``fuar.counterfactual``).

Measurements run in float32 with TF32 disabled, and every batch includes no-op counterfactuals
whose measured effect should be exactly zero; their magnitude is reported as the numerical noise
floor against which real effects must be judged.

Output: ``<cf_dir>/{train,val}/shard_*.pt`` + ``meta.json``.
"""

from __future__ import annotations

import time
from pathlib import Path

import torch

from .config import parse_cli
from .counterfactual import measure_batch
from .data import build_data
from .policies import build_policy, sample_random_masks
from .utils import atomic_torch_save, environment_info, get_device, load_model, save_json, seed_everything


def main() -> None:
    cfg = parse_cli(__doc__)
    cc = cfg.collect
    device = get_device()
    seed_everything(cc.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    model, mcfg, _ = load_model(cfg.ckpt_path(cc.ckpt), device)
    cfg.model, cfg.data = mcfg.model, mcfg.data  # measurements must match the trained model
    data = build_data(cfg.data)
    R, m0 = cfg.model.max_loops, cfg.model.min_loops
    if m0 >= R:
        raise ValueError("no extra loops to measure (min_loops == max_loops)")
    policy = None
    if cc.schedule == "policy":
        policy = build_policy(cfg.policy, selection="topk", device=device)
    out_root = Path(cfg.cf_dir())
    gen = torch.Generator().manual_seed(cc.seed)
    meta = {"config": cfg.to_dict(), "env": environment_info(), "splits": {}}

    for split, n_target in (("train", cc.n_train), ("val", cc.n_val)):
        out_dir = out_root / split
        out_dir.mkdir(parents=True, exist_ok=True)
        for old in out_dir.glob("shard_*.pt"):
            old.unlink()
        buf: list[dict] = []
        n_buf = n_done = n_shards = seq_offset = 0
        null_max, null_sum, null_n = 0.0, 0.0, 0
        t0 = time.time()

        def flush() -> None:
            nonlocal buf, n_buf, n_shards
            if not buf:
                return
            keys = [k for k in buf[0] if k != "null_abs"]
            shard = {k: torch.cat([b[k] for b in buf]) for k in keys}
            atomic_torch_save(shard, out_dir / f"shard_{n_shards:05d}.pt")
            n_shards += 1
            buf, n_buf = [], 0

        eval_iter = iter(()) if split == "train" else data.eval_batches("val", cc.batch_size)
        while n_done < n_target:
            if split == "train":
                batch = data.train_batch(cc.batch_size, gen)
            else:
                batch = next(eval_iter, None)
                if batch is None:
                    print(f"[collect] validation split exhausted after {n_done:,} samples")
                    break
            batch = batch.to(device)
            B, T = batch.x.shape
            rates = cc.rate_min + (cc.rate_max - cc.rate_min) * torch.rand(B, generator=gen)
            if policy is None:
                masks = sample_random_masks(B, T, R, m0, rates, device, gen)
            else:
                policy.selector.rate = rates.to(device)
                masks = model(batch.x, batch.y, controller=policy).masks
            rec = measure_batch(
                model, batch.x, batch.y, masks, cc.samples_per_loop, cc.future_window, cc.cf_chunk, gen,
                cc.null_per_batch,
            )
            seq_local = rec["seq"].long()
            rec["rate"] = rates[seq_local].float()
            rec["seq"] = (rec["seq"] + seq_offset).to(torch.int32)
            seq_offset += B
            if rec["null_abs"].numel():
                null_max = max(null_max, float(rec["null_abs"].max()))
                null_sum += float(rec["null_abs"].sum())
                null_n += rec["null_abs"].numel()
            n = rec["loop"].numel()
            buf.append(rec)
            n_buf += n
            n_done += n
            if n_buf >= cc.shard_size:
                flush()
                rate = n_done / (time.time() - t0)
                print(f"[collect] {split}: {n_done:,}/{n_target:,} samples ({rate:,.0f}/s)")
        flush()
        meta["splits"][split] = {
            "n_samples": n_done, "n_sequences": seq_offset, "n_shards": n_shards,
            "null_abs_max": null_max, "null_abs_mean": null_sum / max(null_n, 1),
        }
        print(f"[collect] {split}: wrote {n_done:,} samples in {n_shards} shard(s); "
              f"numerical noise floor max|delta|={null_max:.2e}")
    save_json(meta, out_root / "meta.json")


if __name__ == "__main__":
    main()
