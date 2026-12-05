"""Shared plumbing: seeding, device/AMP selection, checkpoints, logging, FLOP accounting."""

from __future__ import annotations

import json
import os
import random
import subprocess
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from .config import Config, ModelConfig, config_from_dict
from .model import LoopedTransformer


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def autocast(device: torch.device, mode: str = "auto"):
    """Mixed-precision context. ``auto`` = bf16 on CUDA when supported, else off."""
    if device.type != "cuda" or mode == "none":
        return torch.autocast(device_type=device.type, enabled=False)
    if mode == "auto":
        mode = "bf16" if torch.cuda.is_bf16_supported() else "none"
        if mode == "none":
            return torch.autocast(device_type="cuda", enabled=False)
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16 if mode == "bf16" else torch.float16)


def git_revision() -> str:
    try:
        rev = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
        return rev.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def environment_info() -> dict:
    info = {"torch": torch.__version__, "cuda": torch.version.cuda, "git": git_revision()}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


class JsonlLogger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, **record) -> None:
        record["time"] = time.time()
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")


def save_json(obj, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def atomic_torch_save(obj, path: str | Path) -> None:
    """Write-then-rename so an interrupted job never leaves a truncated checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_model(ckpt_path: str, device: torch.device) -> tuple[LoopedTransformer, Config, dict]:
    """Load a trained model. The architecture comes from the checkpoint, not the caller."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = config_from_dict(ck["config"])
    model = LoopedTransformer(cfg.model)
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), cfg, ck


# ---------------------------------------------------------------------------- FLOP accounting
def block_macs(cfg: ModelConfig, masks: torch.Tensor) -> float:
    """Multiply-accumulates spent in Transformer-block updates for a realised schedule.

    masks: [B, R, T] bool. Per updated token at position t: the four attention projections
    (Q and O for the update itself; K and V once per state change, which is what the cached
    sparse path pays), attention over its t+1 visible tokens (scores + value mixing), and the
    feed-forward network. Returns the average per token (i.e. divided by B*T).
    """
    d, dff = cfg.d_model, cfg.d_ff
    B, R, T = masks.shape
    per_update = 4 * d * d + 2 * d * dff
    ctx = torch.arange(1, T + 1, device=masks.device, dtype=torch.float64)
    m = masks.to(torch.float64)
    total = m.sum() * per_update + (m * ctx).sum() * 2 * d
    return float(total) / (B * T)


def policy_macs(cfg: ModelConfig, policy_macs_per_token: float) -> float:
    """Scoring cost per token: every token is scored once in each extra loop."""
    return policy_macs_per_token * (cfg.max_loops - cfg.min_loops)


def cuda_sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def resolve_estimator_path(cfg: Config) -> Optional[str]:
    path = cfg.policy.utility_ckpt or str(Path(cfg.utility_dir()) / "utility.pt")
    return path if Path(path).exists() else None
