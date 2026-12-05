"""Download a benchmark corpus and tokenise it.

    python -m fuar.prepare_data --config configs/wikitext103.yaml

Writes ``train.bin / val.bin / test.bin`` (uint16 token streams) and ``meta.json`` to
``data.data_dir``. Standard splits are used unchanged and held-out splits are never truncated.

``meta.json`` records, per split, the number of tokens and the number of benchmark units they
encode, so results can be reported in the benchmark's own metric:

* ``unit: word``  word-level perplexity. Words are counted as in the standard WikiText
                  protocol: whitespace-separated tokens plus one end-of-line symbol per line,
                  blank lines included (this reproduces the canonical 245,569 test tokens).
* ``unit: char``  bits per character (enwik8: per byte).
* ``unit: token`` no conversion; perplexity is per model token and tokenizer-specific.

With ``data.rows_are_lines`` the dataset rows are the lines of one running text (WikiText) and
are concatenated verbatim, blank lines included, so the model is charged for every symbol the
benchmark counts. Otherwise rows are separate documents, each followed by the end-of-text token.
"""

from __future__ import annotations

import io
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from .config import DataConfig, parse_cli

ENWIK8_URL = "http://mattmahoney.net/dc/enwik8.zip"


def prepare_enwik8(cfg: DataConfig, out: Path) -> dict:
    """The standard byte-level benchmark: first 90M bytes train, next 5M validation, last 5M test."""
    if cfg.tokenizer != "bytes":
        raise ValueError("enwik8 is a byte-level benchmark: set data.tokenizer=bytes")
    print(f"[prepare_data] downloading {ENWIK8_URL}")
    with urllib.request.urlopen(ENWIK8_URL, timeout=600) as r:
        raw = zipfile.ZipFile(io.BytesIO(r.read())).read("enwik8")
    if len(raw) != 100_000_000:
        raise RuntimeError(f"enwik8 should be 10^8 bytes, got {len(raw)}")
    data = np.frombuffer(raw, dtype=np.uint8).astype(np.uint16)
    splits = {}
    for name, lo, hi in (("train", 0, 90_000_000), ("val", 90_000_000, 95_000_000), ("test", 95_000_000, 100_000_000)):
        data[lo:hi].tofile(out / f"{name}.bin")
        splits[name] = {"n_tokens": hi - lo, "n_units": hi - lo}
        print(f"[prepare_data] {name}: {hi - lo:,} bytes")
    return {"vocab_size": 256, "tokenizer": "bytes", "unit": "char", "splits": splits}


def prepare_hf(cfg: DataConfig, out: Path) -> dict:
    from datasets import load_dataset

    if cfg.tokenizer == "gpt2":
        import tiktoken

        enc = tiktoken.get_encoding("gpt2")
        vocab_size, eot = enc.n_vocab, [enc.eot_token]
        encode_batch = enc.encode_ordinary_batch
    elif cfg.tokenizer == "bytes":
        vocab_size, eot = 256, [0]
        encode_batch = lambda texts: [list(t.encode("utf-8")) for t in texts]
    else:
        raise ValueError(f"unknown data.tokenizer {cfg.tokenizer!r}")

    def count_units(text: str) -> int:
        if cfg.unit == "word":
            return len(text.split()) + 1  # + end-of-line / end-of-document symbol
        if cfg.unit == "char":
            return len(text.encode("utf-8")) if cfg.tokenizer == "bytes" else len(text)
        return 0

    args = [cfg.hf_path] + ([cfg.hf_name] if cfg.hf_name else [])
    splits = {}
    for name, split, max_docs in (("train", cfg.split_train, cfg.max_docs), ("val", cfg.split_val, 0), ("test", cfg.split_test, 0)):
        ds = load_dataset(*args, split=split, **cfg.hf_kwargs)
        if max_docs:
            ds = ds.select(range(min(max_docs, len(ds))))
        n_tokens = n_units = 0
        with open(out / f"{name}.bin", "wb") as f:
            for start in range(0, len(ds), 1000):
                rows = ds[start : start + 1000][cfg.text_field]
                if cfg.rows_are_lines:  # restore the blank lines the Hub copy stores as ""
                    texts = [t if t else " \n" for t in rows]
                else:
                    texts = [t for t in rows if t and t.strip()]
                for text, ids in zip(texts, encode_batch(texts)):
                    arr = np.asarray(ids + ([] if cfg.rows_are_lines else eot), dtype=np.uint16)
                    arr.tofile(f)
                    n_tokens += arr.size
                    n_units += count_units(text)
        if cfg.unit == "token":
            n_units = n_tokens
        splits[name] = {"n_tokens": n_tokens, "n_units": n_units}
        print(f"[prepare_data] {name}: {n_tokens:,} tokens, {n_units:,} {cfg.unit}s")
    return {"vocab_size": vocab_size, "tokenizer": cfg.tokenizer, "unit": cfg.unit, "splits": splits,
            "source": " ".join(args), "max_train_docs": cfg.max_docs}


def main() -> None:
    cfg = parse_cli(__doc__).data
    out = Path(cfg.data_dir)
    if (out / "meta.json").exists():
        print(f"[prepare_data] {out} is already prepared; delete it to rebuild")
        return
    out.mkdir(parents=True, exist_ok=True)
    meta = prepare_enwik8(cfg, out) if cfg.source == "enwik8" else prepare_hf(cfg, out)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[prepare_data] wrote {out / 'meta.json'}")


if __name__ == "__main__":
    main()
