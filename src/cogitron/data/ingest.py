"""Data ingestion — Hugging Face Datasets course patterns + local files."""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

from cogitron.data.audit import audit_texts
from cogitron.security import validate_public_https_url

from datasets import Dataset, DatasetDict, load_dataset
from tqdm import tqdm

from cogitron.data.tokenizer import CogitronTokenizer


def _iter_local_texts(path: Path) -> Iterator[str]:
    if path.is_file():
        files = [path]
    else:
        files = sorted(
            p
            for p in path.rglob("*")
            if p.suffix.lower() in {".txt", ".md", ".jsonl", ".json"} and p.is_file()
        )
    for fp in files:
        if fp.suffix.lower() == ".jsonl":
            with fp.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        yield line
                        continue
                    if isinstance(obj, str):
                        yield obj
                    elif isinstance(obj, dict):
                        for key in ("text", "content", "body"):
                            if key in obj and isinstance(obj[key], str):
                                yield obj[key]
                                break
        elif fp.suffix.lower() == ".json":
            data = json.loads(fp.read_text(encoding="utf-8", errors="ignore"))
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, str):
                        yield item
                    elif isinstance(item, dict) and "text" in item:
                        yield str(item["text"])
            elif isinstance(data, dict) and "text" in data:
                yield str(data["text"])
        else:
            text = fp.read_text(encoding="utf-8", errors="ignore").strip()
            if text:
                yield text


def normalize_source(source: str) -> str:
    """Turn friendly URL forms into something the ingestion pipeline understands.

    Examples
    --------
    ``https://huggingface.co/datasets/wikitext`` -> ``hf://wikitext``
    ``https://huggingface.co/datasets/roneneldan/TinyStories`` -> ``hf://roneneldan/TinyStories``
    Direct file URLs (``https://…/alice.txt``) are downloaded as-is.
    """
    s = str(source or "").strip().strip("\"'")
    if not s:
        return s
    if s.startswith("hf://"):
        return "hf://" + s[len("hf://"):].lstrip("/")
    if s.startswith("hf:"):
        return "hf://" + s[len("hf:"):].lstrip("/")

    for marker in ("huggingface.co/datasets/", "hf.co/datasets/"):
        if marker in s and "/resolve/" not in s:
            rest = s.split(marker, 1)[1].split("?", 1)[0].split("#", 1)[0]
            parts = [part for part in rest.split("/") if part]
            if len(parts) >= 2:
                return f"hf://{parts[0]}/{parts[1]}"
            if parts:
                return f"hf://{parts[0]}"
    return s


def _is_http(source: str) -> bool:
    return bool(re.match(r"^https?://", source, re.IGNORECASE))


class _SafeRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validate_public_https_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download_url(url: str, cache_dir: str | Path = "data/raw/url_cache") -> Path:
    """Download a public HTTPS dataset URL, validating every redirect target."""
    validate_public_https_url(url)
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    parsed = urlparse(url)
    base = Path(parsed.path).name or "dataset"
    stem = Path(base).stem or "dataset"
    suffix = Path(base).suffix or ".txt"
    # Cache per URL: two sources that share a filename must not collide.
    digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:8]
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{stem}-{digest}{suffix}")
    dest = cache / name
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    request = Request(url, headers={"User-Agent": "Cogitron/0.1 (+dataset ingest)"})
    opener = build_opener(_SafeRedirectHandler())
    with opener.open(request, timeout=180) as response, dest.open("wb") as handle:
        shutil.copyfileobj(response, handle)
    if dest.stat().st_size == 0:
        raise RuntimeError(f"Downloaded file is empty: {url}")
    return dest


def _parse_hf_source(source: str) -> tuple[str, str | None, str | None]:
    """
    Accept:
      hf://wikitext/wikitext-2-raw-v1
      hf://wikitext/wikitext-2-raw-v1:train
      openai/gsm8k
      openai/gsm8k:main
    """
    raw = source.strip()
    if raw.startswith("hf://"):
        raw = raw[5:]
    split = None
    config = None
    if ":" in raw:
        # last :segment may be split name if no /
        left, maybe = raw.rsplit(":", 1)
        if "/" in left or maybe in {"train", "validation", "test", "main"}:
            raw, split = left, maybe
    parts = raw.split("/")
    if len(parts) >= 2:
        # dataset_id = org/name or name; config optional as third segment rarely
        dataset_id = "/".join(parts[:2]) if parts[0] and parts[1] else parts[0]
        if len(parts) > 2:
            config = "/".join(parts[2:])
    else:
        dataset_id = raw
    return dataset_id, config, split


def _pick_text_column(columns: list[str], preferred: str | None) -> str:
    if preferred and preferred in columns:
        return preferred
    for name in ("text", "content", "document", "passage", "article"):
        if name in columns:
            return name
    raise ValueError(f"Could not find a text column in {columns}. Pass --text-column.")


def load_texts_from_source(
    source: str,
    *,
    text_column: str | None = None,
    max_samples: int | None = None,
    split: str | None = None,
) -> list[str]:
    texts: list[str] = []
    source = normalize_source(source)

    def _collect(local_path: Path) -> None:
        for t in _iter_local_texts(local_path):
            t = t.strip()
            if t:
                texts.append(t)
            if max_samples is not None and len(texts) >= max_samples:
                break

    if _is_http(source):
        _collect(download_url(source))
        return texts

    path = Path(source)
    if path.exists():
        _collect(path)
        return texts

    dataset_id, config, split_from_src = _parse_hf_source(source)
    split = split or split_from_src
    kwargs: dict[str, Any] = {}
    if config:
        kwargs["name"] = config

    if split:
        ds = load_dataset(dataset_id, split=split, **kwargs)
        columns = list(ds.column_names)
        col = _pick_text_column(columns, text_column)
        for row in tqdm(ds, desc=f"ingest {dataset_id}", disable=None):
            val = row[col]
            if val is None:
                continue
            texts.append(str(val).strip())
            if max_samples is not None and len(texts) >= max_samples:
                break
    else:
        dsd = load_dataset(dataset_id, **kwargs)
        if not isinstance(dsd, DatasetDict):
            dsd = DatasetDict({"train": dsd})
        # prefer train, else first split
        use_split = "train" if "train" in dsd else next(iter(dsd.keys()))
        ds = dsd[use_split]
        col = _pick_text_column(list(ds.column_names), text_column)
        for row in tqdm(ds, desc=f"ingest {dataset_id}:{use_split}", disable=None):
            val = row[col]
            if val is None:
                continue
            texts.append(str(val).strip())
            if max_samples is not None and len(texts) >= max_samples:
                break

    return [t for t in texts if t]


def deduplicate_texts(texts: list[str]) -> tuple[list[str], int]:
    """Remove exact duplicates after whitespace normalization, preserving order."""
    unique: list[str] = []
    seen: set[str] = set()
    for text in texts:
        normalized = " ".join(str(text).split())
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        unique.append(str(text).strip())
    return unique, len(texts) - len(unique)


def split_texts(
    texts: list[str], train_ratio: float, seed: int
) -> tuple[list[str], list[str]]:
    """Create deterministic, non-empty document splits without train/val leakage."""
    if not 0.0 < float(train_ratio) < 1.0:
        raise ValueError("train_ratio must be strictly between 0 and 1")
    if len(texts) < 2:
        raise ValueError(
            "At least two unique documents are required for separate train and "
            "validation splits; ingest a larger corpus."
        )
    import random

    order = list(range(len(texts)))
    random.Random(seed).shuffle(order)
    n_train = min(len(texts) - 1, max(1, int(len(texts) * train_ratio)))
    train_texts = [texts[i] for i in order[:n_train]]
    val_texts = [texts[i] for i in order[n_train:]]
    return train_texts, val_texts


def split_texts_three_way(
    texts: list[str], train_ratio: float, test_ratio: float, seed: int
) -> tuple[list[str], list[str], list[str]]:
    """Create deterministic, non-empty, pairwise-disjoint train/val/test splits."""
    train_ratio, test_ratio = float(train_ratio), float(test_ratio)
    if not math.isfinite(train_ratio) or not math.isfinite(test_ratio):
        raise ValueError("train_ratio and test_ratio must be finite")
    if train_ratio <= 0 or test_ratio <= 0 or train_ratio + test_ratio >= 1:
        raise ValueError("train_ratio and test_ratio must be positive and sum to less than 1")
    if len(texts) < 3:
        raise ValueError("At least three unique documents are required for train, validation, and test")
    import random
    order = list(range(len(texts)))
    random.Random(seed).shuffle(order)
    n_train = min(len(texts) - 2, max(1, int(len(texts) * train_ratio)))
    n_test = min(len(texts) - n_train - 1, max(1, int(len(texts) * test_ratio)))
    train = [texts[i] for i in order[:n_train]]
    val = [texts[i] for i in order[n_train:len(texts) - n_test]]
    test = [texts[i] for i in order[len(texts) - n_test:]]
    return train, val, test


def ingest(
    source: str,
    out_dir: str | Path,
    *,
    text_column: str | None = "text",
    train_ratio: float = 0.90,
    test_ratio: float | None = None,
    max_samples: int | None = None,
    seed: int = 42,
    tokenizer_cfg: dict[str, Any] | None = None,
    split: str | None = None,
    license_name: str | None = None,
    source_revision: str | None = None,
) -> dict[str, Any]:
    if max_samples is not None and max_samples < 1:
        raise ValueError("max_samples must be at least 1")
    if not math.isfinite(float(train_ratio)) or not 0.0 < float(train_ratio) < 1.0:
        raise ValueError("train_ratio must be strictly between 0 and 1")
    if test_ratio is None:
        test_ratio = min(0.05, (1.0 - float(train_ratio)) / 2.0)
    if not math.isfinite(float(test_ratio)) or float(test_ratio) <= 0:
        raise ValueError("test_ratio must be finite and positive")
    if float(train_ratio) + float(test_ratio) >= 1:
        raise ValueError("train_ratio and test_ratio must be positive and sum to less than 1")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    texts = load_texts_from_source(
        source,
        text_column=text_column,
        max_samples=max_samples,
        split=split,
    )
    if not texts:
        raise RuntimeError(f"No texts ingested from: {source}")

    raw_text_count = len(texts)
    audit = audit_texts(texts, source=str(source))
    texts, duplicates_removed = deduplicate_texts(texts)
    if len(texts) < 3:
        raise ValueError(
            "Ingestion needs at least three unique non-empty documents for "
            "train, validation, and test splits."
        )

    # train tokenizer if requested
    tok_cfg = dict(tokenizer_cfg or {"backend": "tiktoken_gpt2"})
    if tok_cfg.get("backend") == "train_bpe":
        tokenizer = CogitronTokenizer.from_config(tok_cfg, texts=texts)
    else:
        tokenizer = CogitronTokenizer.from_config(tok_cfg)
    tokenizer.save(out_dir / "tokenizer")

    n = len(texts)
    train_texts, val_texts, test_texts = split_texts_three_way(texts, train_ratio, test_ratio, seed)

    train_ds = Dataset.from_dict({"text": train_texts})
    val_ds = Dataset.from_dict({"text": val_texts})
    test_ds = Dataset.from_dict({"text": test_texts})
    train_path = out_dir / "train"
    val_path = out_dir / "val"
    test_path = out_dir / "test"
    train_ds.save_to_disk(str(train_path))
    val_ds.save_to_disk(str(val_path))
    test_ds.save_to_disk(str(test_path))

    # RSI seed prompts: short prefixes
    prompts_path = out_dir / "rsi_prompts.txt"
    with prompts_path.open("w", encoding="utf-8") as f:
        for t in train_texts[: min(256, len(train_texts))]:
            prompt = re.split(r"[.!?]\s+", t, maxsplit=1)[0][:120].strip()
            if len(prompt) >= 8:
                f.write(prompt + "\n")

    meta = {
        "source": str(source),
        "num_texts": n,
        "num_raw_texts": raw_text_count,
        "duplicates_removed": duplicates_removed,
        "num_unique_texts": n,
        "train_ratio": float(train_ratio),
        "seed": int(seed),
        "train_chars": sum(len(t) for t in train_texts),
        "val_chars": sum(len(t) for t in val_texts),
        "train_val_overlap": 0,
        "train_test_overlap": 0,
        "val_test_overlap": 0,
        "test_ratio": float(test_ratio),
        "num_test": len(test_texts),
        "test_chars": sum(len(t) for t in test_texts),
        "num_train": len(train_texts),
        "num_val": len(val_texts),
        "vocab_size": tokenizer.vocab_size,
        "tokenizer_backend": tokenizer.backend,
        "train_path": str(train_path),
        "val_path": str(val_path),
        "test_path": str(test_path),
        "tokenizer_path": str(out_dir / "tokenizer"),
        "rsi_prompts_path": str(prompts_path),
        "audit": audit,
        "audit_status": audit["status"],
    }
    (out_dir / "ingest_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    manifest = {"source": str(source), "source_split": split, "source_revision": source_revision,
                "license": license_name, "license_status": "provided" if license_name else "not_recorded",
                "num_documents": n, "num_raw_documents": raw_text_count,
                "duplicates_removed": duplicates_removed,
                "audit_status": audit["status"], "audit_warnings": audit["warnings"],
                "train_ratio": float(train_ratio), "test_ratio": float(test_ratio), "seed": int(seed)}
    (out_dir / "data_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    meta["manifest_path"] = str(out_dir / "data_manifest.json")
    return meta
