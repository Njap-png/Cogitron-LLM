"""Read-only audit of the actual TinyStories text used by Cogitron.

Samples deterministic documents from each existing processed split and reports
basic narrative/text statistics. It never downloads data or changes checkpoints.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from statistics import mean, median

import yaml
from datasets import load_from_disk

from cogitron.data.tokenizer import CogitronTokenizer


SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\\s+")
WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
REPLACEMENT = "\\ufffd"


def percentile(values: list[int], p: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    pos = (len(values) - 1) * p
    lo, hi = int(pos), min(int(pos) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def analyze_document(text: str, tokenizer: CogitronTokenizer) -> dict:
    text = text.strip()
    words = WORD_RE.findall(text)
    sentences = [s.strip() for s in SENTENCE_SPLIT.split(text) if s.strip()]
    normalized_sentences = [" ".join(s.lower().split()) for s in sentences]
    duplicate_sentence_count = sum(n - 1 for n in Counter(normalized_sentences).values() if n > 1)
    alpha = sum(ch.isalpha() for ch in text)
    visible = sum(not ch.isspace() for ch in text)
    return {
        "characters": len(text),
        "words": len(words),
        "tokens": len(tokenizer.encode(text)) + 1,
        "sentences_heuristic": len(sentences),
        "mean_words_per_sentence": round(len(words) / max(1, len(sentences)), 2),
        "unique_word_ratio": round(len({w.lower() for w in words}) / max(1, len(words)), 4),
        "duplicate_sentences": duplicate_sentence_count,
        "replacement_characters": text.count(REPLACEMENT),
        "non_alphabetic_visible_ratio": round((visible - alpha) / max(1, visible), 4),
        "starts_with_capital": bool(text and text[0].isupper()),
        "ends_with_sentence_punctuation": bool(text.rstrip().endswith((".", "!", "?", '"', "'"))),
    }


def choose_samples(rows: list[dict], column: str, tokenizer: CogitronTokenizer,
                   count: int, seed: int) -> list[dict]:
    candidates = []
    for idx, row in enumerate(rows):
        raw = row.get(column)
        if raw is None:
            continue
        text = str(raw).strip()
        if text:
            stats = analyze_document(text, tokenizer)
            candidates.append({"row_index": idx, "text": text, "stats": stats})
    if not candidates:
        return []
    rng = random.Random(seed)
    # Include short, middle, long and random examples so review is not length-biased.
    ordered = sorted(candidates, key=lambda x: x["stats"]["tokens"])
    chosen = []
    for fraction in (0.05, 0.25, 0.50, 0.75, 0.95):
        if len(chosen) >= count:
            break
        item = ordered[round((len(ordered) - 1) * fraction)]
        if item not in chosen:
            chosen.append(item)
    remaining = [x for x in candidates if x not in chosen]
    rng.shuffle(remaining)
    chosen.extend(remaining[: max(0, count - len(chosen))])
    return [
        {
            "row_index": x["row_index"],
            "stats": x["stats"],
            "text": x["text"][:2400],
            "truncated": len(x["text"]) > 2400,
        }
        for x in chosen[:count]
    ]


def audit_split(path: Path, column: str, tokenizer: CogitronTokenizer,
                samples: int, seed: int) -> dict:
    dataset = load_from_disk(str(path))
    texts = [str(row.get(column, "")).strip() for row in dataset]
    texts = [t for t in texts if t]
    stats = [analyze_document(t, tokenizer) for t in texts]
    token_lengths = [s["tokens"] for s in stats]
    normalized = [" ".join(t.lower().split()) for t in texts]
    duplicate_count = sum(n - 1 for n in Counter(normalized).values() if n > 1)
    return {
        "rows": len(dataset),
        "nonempty_documents": len(texts),
        "exact_normalized_duplicates": duplicate_count,
        "document_statistics": {
            key: {
                "min": min(vals, default=0),
                "median": median(vals) if vals else 0,
                "mean": round(mean(vals), 2) if vals else 0,
                "p90": round(percentile(vals, 0.90), 2),
                "p95": round(percentile(vals, 0.95), 2),
                "max": max(vals, default=0),
            }
            for key, vals in {
                "tokens_including_eos": token_lengths,
                "words": [s["words"] for s in stats],
                "sentences_heuristic": [s["sentences_heuristic"] for s in stats],
                "unique_word_ratio": [int(s["unique_word_ratio"] * 10000) for s in stats],
            }.items()
        },
        "documents_with_replacement_characters": sum(s["replacement_characters"] > 0 for s in stats),
        "documents_with_duplicate_sentences": sum(s["duplicate_sentences"] > 0 for s in stats),
        "documents_without_terminal_punctuation": sum(not s["ends_with_sentence_punctuation"] for s in stats),
        "sampled_documents": choose_samples(list(dataset), column, tokenizer, samples, seed),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/tinystories-t4-context256.yaml")
    parser.add_argument("--output", default="reports/story-corpus-quality/corpus-audit.json")
    parser.add_argument("--samples-per-split", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261216)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    data = cfg["data"]
    processed = Path(data.get("processed_dir", "data/processed"))
    tokenizer_path = processed / "tokenizer"
    tokenizer = CogitronTokenizer.load(tokenizer_path)
    column = data.get("text_column", "text")

    splits = {}
    for name, key in (("train", "train_path"), ("validation", "val_path"), ("test", "test_path")):
        path = Path(data.get(key, processed / name))
        if not path.exists():
            raise FileNotFoundError(f"Missing processed {name} split: {path}")
        splits[name] = audit_split(path, column, tokenizer, args.samples_per_split,
                                   args.seed + len(splits))

    report = {
        "config": args.config,
        "tokenizer": {
            "backend": tokenizer.backend,
            "vocab_size": tokenizer.vocab_size,
            "eos_token": tokenizer.eos_token,
            "eos_token_id": tokenizer.eos_token_id,
        },
        "sampling": {
            "seed": args.seed,
            "samples_per_split": args.samples_per_split,
            "selection": "length-stratified anchors plus deterministic random examples",
            "sample_text_limit_characters": 2400,
        },
        "splits": splits,
        "limitations": [
            "Sentence segmentation and lexical statistics are heuristic, not a grammar or narrative-understanding model.",
            "The sampled raw text is the evidence for human review; aggregate statistics must not be treated as proof of quality.",
            "The test split is sampled only for inspection; do not tune training decisions against test examples.",
        ],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\\n", encoding="utf-8")
    print(json.dumps({
        "output": str(output),
        "documents": {name: split["nonempty_documents"] for name, split in splits.items()},
        "samples": {name: len(split["sampled_documents"]) for name, split in splits.items()},
        "duplicate_documents": {name: split["exact_normalized_duplicates"] for name, split in splits.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
