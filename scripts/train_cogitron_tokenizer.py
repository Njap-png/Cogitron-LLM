"""Train Cogitron's 96K byte-level BPE tokenizer and compare it with GPT-2.

CPU-only; reads only the pinned train and validation files. The test split is
never downloaded or opened.

Usage:
  HF_TOKEN=... python scripts/train_cogitron_tokenizer.py \
    --output-dir artifacts/tokenizers/cogitron-bpe-96k
"""
from __future__ import annotations

import argparse
import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from cogitron.data.tokenizer import CogitronTokenizer

DATASET_REPO = "teddyoas/cogitron-lexical-data"
DATASET_REVISION = "55b9f8e2cc4668cdc0459c06a1fed766276cf034"
DATASET_DIR = "versions/quality-v3/lexical_examples_cc_by_4.0"
SPECIAL_TOKENS = [
    "<|endoftext|>",
    "<|task_definition|>",
    "<|task_synonyms|>",
    "<|task_antonyms|>",
    "<|task_example|>",
]


def download_split(split: str, token: str) -> Path:
    return Path(
        hf_hub_download(
            repo_id=DATASET_REPO,
            repo_type="dataset",
            filename=f"{DATASET_DIR}/{split}.jsonl",
            revision=DATASET_REVISION,
            token=token,
        )
    )


def training_texts(path: Path) -> Iterator[str]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if not row.get("training_eligible", False):
                continue
            prompt = str(row.get("prompt", "")).strip()
            response = str(row.get("response", "")).strip()
            if prompt and response:
                yield prompt
                yield response


def percentile(values: list[int], fraction: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int((len(ordered) - 1) * fraction))]


def measure(path: Path, tokenizer: Any, split: str) -> dict[str, Any]:
    examples = 0
    source_lengths: list[int] = []
    response_lengths: list[int] = []
    total_tokens = 0
    total_characters = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if not row.get("training_eligible", False):
                continue
            prompt = str(row.get("prompt", "")).strip()
            response = str(row.get("response", "")).strip()
            if not prompt or not response:
                continue
            source_ids = tokenizer.encode(prompt)
            target_ids = tokenizer.encode(response)
            source_lengths.append(len(source_ids))
            response_lengths.append(len(target_ids))
            total_tokens += len(source_ids) + len(target_ids)
            total_characters += len(prompt) + len(response)
            examples += 1
    return {
        "split": split,
        "eligible_pairs": examples,
        "total_prompt_response_tokens": total_tokens,
        "characters_per_token": round(total_characters / max(total_tokens, 1), 4),
        "prompt_token_lengths": {
            "p50": percentile(source_lengths, 0.50),
            "p90": percentile(source_lengths, 0.90),
            "p95": percentile(source_lengths, 0.95),
            "p99": percentile(source_lengths, 0.99),
            "max": max(source_lengths, default=0),
        },
        "response_token_lengths": {
            "p50": percentile(response_lengths, 0.50),
            "p90": percentile(response_lengths, 0.90),
            "p95": percentile(response_lengths, 0.95),
            "p99": percentile(response_lengths, 0.99),
            "max": max(response_lengths, default=0),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="artifacts/tokenizers/cogitron-bpe-96k")
    parser.add_argument("--vocab-size", type=int, default=96000)
    parser.add_argument("--min-frequency", type=int, default=2)
    args = parser.parse_args()
    if args.vocab_size < 256:
        raise ValueError("--vocab-size must be at least 256 for byte-level BPE")

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN must be supplied through the environment")

    train_path = download_split("train", token)
    validation_path = download_split("validation", token)

    # The iterator deliberately receives the train file only. Validation is
    # downloaded solely for post-training measurement; test is never accessed.
    tokenizer = CogitronTokenizer.from_config(
        {
            "backend": "train_bpe",
            "train_vocab_size": args.vocab_size,
            "min_frequency": args.min_frequency,
            "special_tokens": SPECIAL_TOKENS,
        },
        texts=training_texts(train_path),
    )
    pad_id = tokenizer.ensure_pad_token()
    output_dir = Path(args.output_dir)
    tokenizer.save(output_dir)

    reloaded = CogitronTokenizer.load(output_dir)
    samples = [
        "Cogitron learns language from data.",
        "naïve café — 東京 — العربية — हिन्दी",
        "rareword𐍈🧠",
    ]
    round_trip = []
    for sample in samples:
        decoded = reloaded.decode(reloaded.encode(sample))
        round_trip.append({"input": sample, "decoded": decoded, "exact": decoded == sample})
    if not all(item["exact"] for item in round_trip):
        raise RuntimeError("Tokenizer failed byte-level Unicode round-trip validation")

    gpt2 = AutoTokenizer.from_pretrained("gpt2", token=token)
    reports = {}
    for split, path in (("train", train_path), ("validation", validation_path)):
        reports[split] = {
            "gpt2": measure(path, gpt2, split),
            "cogitron_bpe_96k": measure(path, reloaded, split),
        }

    result = {
        "tokenizer": "Cogitron-BPE-96K",
        "requested_vocab_size": args.vocab_size,
        "actual_vocab_size_including_pad": reloaded.vocab_size,
        "eos_token": reloaded.eos_token,
        "eos_token_id": reloaded.eos_token_id,
        "pad_token": reloaded.pad_token,
        "pad_token_id": pad_id,
        "special_tokens": SPECIAL_TOKENS,
        "dataset": DATASET_REPO,
        "dataset_revision": DATASET_REVISION,
        "tokenizer_training_split": "train",
        "validation_used_for_training": False,
        "heldout_test_touched": False,
        "unicode_round_trip": round_trip,
        "comparison": reports,
    }
    (output_dir / "comparison_report.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
