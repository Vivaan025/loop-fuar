"""Typed experiment configuration: dataclasses + YAML files + ``a.b=c`` command-line overrides.

Every entry point takes ``--config path.yaml`` followed by any number of dotted overrides,
e.g. ``python -m fuar.train --config configs/wikitext103.yaml train.seed=1 train.lr=3e-4``.
The fully resolved config is saved next to every artifact so each result is reproducible.
"""

from __future__ import annotations

import argparse
import dataclasses
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml


@dataclass
class ModelConfig:
    vocab_size: int = 50257
    d_model: int = 512
    n_heads: int = 8
    d_ff: int = 2048
    max_loops: int = 4  # R: total recurrent depth
    min_loops: int = 1  # loops every token always receives (must be >= 1)
    share_weights: bool = True  # False -> standard Transformer with max_loops distinct layers
    dropout: float = 0.0
    tie_embeddings: bool = True
    max_seq_len: int = 1024
    rope_base: float = 10000.0


@dataclass
class DataConfig:
    # Benchmark corpus, tokenised once by `python -m fuar.prepare_data`.
    seq_len: int = 512
    data_dir: str = "data/wikitext103"
    source: str = "hf"  # "hf" (Hugging Face Hub dataset) | "enwik8" (official archive, 90M/5M/5M split)
    tokenizer: str = "gpt2"  # "gpt2" (BPE, 50257 tokens) | "bytes" (256 tokens)
    unit: str = "word"  # benchmark unit for the reported metric: "word" | "char" | "token"
    hf_path: str = "Salesforce/wikitext"
    hf_name: str = "wikitext-103-v1"
    hf_kwargs: dict = field(default_factory=dict)
    text_field: str = "text"
    rows_are_lines: bool = True  # rows are lines of one running text (WikiText), not documents
    split_train: str = "train"
    split_val: str = "validation"
    split_test: str = "test"
    max_docs: int = 0  # 0 = all documents (train split only; held-out splits are never truncated)


@dataclass
class TrainConfig:
    out_dir: str = "runs/default"
    seed: int = 0
    batch_size: int = 64
    grad_accum: int = 1
    max_steps: int = 20_000
    lr: float = 6e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 1_000
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    amp: str = "auto"  # "auto" | "bf16" | "fp16" | "none"
    # Compute schedule used for the extra loops while training:
    #   "full"   - every token gets every loop (conventional looped Transformer, Stage 1)
    #   "random" - random token subsets at a random per-sequence budget (policy-agnostic backbone)
    #   "policy" - masks chosen by `policy` at a random per-sequence budget (Stage 4)
    schedule: str = "random"
    p_full: float = 0.2  # probability a sequence trains at full depth under "random"/"policy"
    rate_min: float = 0.0
    rate_max: float = 1.0
    init_from: str = ""  # checkpoint to initialise weights from (Stage 4 fine-tuning)
    resume: bool = True  # resume from out_dir/last.pt when present
    log_interval: int = 50
    eval_interval: int = 1_000
    eval_batches: int = 50
    ckpt_interval: int = 1_000


@dataclass
class PolicyConfig:
    name: str = "random"  # full | fixed | random | entropy | utility | oracle
    rate: float = 0.5  # fraction of tokens updated in each extra loop
    selection: str = "topk"  # "topk" (per sequence, exact budget) | "threshold" (causal, calibrated)
    depth: int = 4  # for "fixed"
    alpha: float = 1.0  # weight on self-value
    beta: float = 1.0  # weight on future-value
    utility_ckpt: str = ""
    oracle_kind: str = "total"  # self | future | total
    oracle_window: int = 64
    oracle_chunk: int = 64
    seed: int = 0


@dataclass
class CollectConfig:
    out_dir: str = ""  # default: <train.out_dir>/cf
    ckpt: str = ""  # default: <train.out_dir>/last.pt
    n_train: int = 400_000
    n_val: int = 100_000
    batch_size: int = 16
    samples_per_loop: int = 8  # counterfactual tokens per sequence per extra loop
    future_window: int = 64  # W: future positions whose loss change is recorded
    cf_chunk: int = 64  # counterfactual copies evaluated per forward pass
    rate_min: float = 0.0
    rate_max: float = 1.0
    schedule: str = "random"  # "random" | "policy" (base schedules drawn from `policy`)
    shard_size: int = 50_000
    null_per_batch: int = 4  # null (no-op) counterfactuals per batch to measure numerical noise
    seed: int = 0


@dataclass
class UtilityConfig:
    out_dir: str = ""  # default: <train.out_dir>/utility
    cf_dir: str = ""  # default: <train.out_dir>/cf
    hidden: int = 128
    window: int = 0  # future window used for the target (0 = everything recorded)
    gamma: float = 1.0  # w_ij = gamma^(j-i-1)
    epochs: int = 10
    batch_size: int = 2048
    lr: float = 1e-3
    weight_decay: float = 0.01
    huber_delta: float = 3.0  # in units of target std
    seed: int = 0


@dataclass
class EvalConfig:
    out_dir: str = ""  # default: <train.out_dir>/eval
    ckpt: str = ""
    split: str = "test"
    batch_size: int = 32
    max_batches: int = 100  # 0 = the whole split
    # 0: evenly spaced non-overlapping windows (fast policy comparison on a subset).
    # >0: sliding window over the split, every token scored once with >= seq_len - stride
    #     tokens of context. Use with max_batches=0 for reportable benchmark numbers.
    stride: int = 0
    policies: list = field(default_factory=lambda: ["random", "entropy", "self", "future", "fuar"])
    rates: list = field(default_factory=lambda: [0.125, 0.25, 0.5, 0.75])
    selection: str = "topk"
    calib_batches: int = 20  # batches of the validation split used to calibrate thresholds
    n_boot: int = 2000
    oracle_batches: int = 4  # oracle policies are expensive; evaluated on this many batches only
    seed: int = 0


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    collect: CollectConfig = field(default_factory=CollectConfig)
    utility: UtilityConfig = field(default_factory=UtilityConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    # Resolved default locations -------------------------------------------------------------
    def ckpt_path(self, override: str = "") -> str:
        return override or str(Path(self.train.out_dir) / "last.pt")

    def cf_dir(self) -> str:
        return self.collect.out_dir or str(Path(self.train.out_dir) / "cf")

    def utility_dir(self) -> str:
        return self.utility.out_dir or str(Path(self.train.out_dir) / "utility")

    def eval_dir(self) -> str:
        return self.eval.out_dir or str(Path(self.train.out_dir) / "eval")


def _coerce(value: Any, tp: Any, where: str) -> Any:
    origin = typing.get_origin(tp)
    if origin in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        return None if value is None else _coerce(value, args[0], where)
    if dataclasses.is_dataclass(tp):
        if not isinstance(value, dict):
            raise TypeError(f"{where}: expected a mapping")
        return _from_dict(tp, value, where)
    if tp is bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.lower() in ("true", "false"):
            return value.lower() == "true"
        raise TypeError(f"{where}: expected bool, got {value!r}")
    if tp is int:
        if isinstance(value, bool) or (isinstance(value, float) and value != int(value)):
            raise TypeError(f"{where}: expected int, got {value!r}")
        return int(value)
    if tp is float:
        return float(value)
    if tp is str:
        return str(value)
    if tp in (list, dict) or origin in (list, dict):
        base = origin or tp
        if not isinstance(value, base):
            raise TypeError(f"{where}: expected {base.__name__}, got {value!r}")
        return value
    return value


def _from_dict(cls: Any, d: dict, where: str = "") -> Any:
    hints = typing.get_type_hints(cls)
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = set(d) - known
    if unknown:
        raise KeyError(f"unknown config key(s) under '{where or 'root'}': {sorted(unknown)}")
    kwargs = {k: _coerce(v, hints[k], f"{where}.{k}".lstrip(".")) for k, v in d.items()}
    return cls(**kwargs)


def _deep_update(base: dict, new: dict) -> dict:
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path: Optional[str] = None, overrides: Optional[list[str]] = None) -> Config:
    raw: dict = Config().to_dict()
    if path:
        with open(path, "r", encoding="utf-8") as f:
            _deep_update(raw, yaml.safe_load(f) or {})
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must look like key.sub=value, got {item!r}")
        key, val = item.split("=", 1)
        node = raw
        parts = key.split(".")
        for p in parts[:-1]:
            if not isinstance(node.get(p), dict):
                raise KeyError(f"unknown config section in override {item!r}")
            node = node[p]
        if parts[-1] not in node:
            raise KeyError(f"unknown config key in override {item!r}")
        node[parts[-1]] = yaml.safe_load(val)
    cfg = _from_dict(Config, raw)
    validate(cfg)
    return cfg


def config_from_dict(d: dict) -> Config:
    cfg = _from_dict(Config, _deep_update(Config().to_dict(), d))
    validate(cfg)
    return cfg


def validate(cfg: Config) -> None:
    m = cfg.model
    if m.d_model % m.n_heads or (m.d_model // m.n_heads) % 2:
        raise ValueError("d_model / n_heads must be an even integer (rotary embeddings)")
    if not 1 <= m.min_loops <= m.max_loops:
        raise ValueError("need 1 <= model.min_loops <= model.max_loops")
    if cfg.data.seq_len > m.max_seq_len:
        raise ValueError("data.seq_len exceeds model.max_seq_len")
    if cfg.train.schedule not in ("full", "random", "policy"):
        raise ValueError(f"unknown train.schedule {cfg.train.schedule!r}")
    if cfg.collect.future_window >= cfg.data.seq_len:
        raise ValueError("collect.future_window must be smaller than data.seq_len")


def parse_cli(description: str = "") -> Config:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config", type=str, default=None, help="YAML config file")
    ap.add_argument("overrides", nargs="*", help="dotted overrides, e.g. train.seed=1")
    args = ap.parse_args()
    return load_config(args.config, args.overrides)
