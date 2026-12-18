"""CPU-only audit of supervised prompt/response data before another GPU run.

Usage:
  HF_TOKEN=... python scripts/audit_supervised_pairs.py --output v4_data_audit.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

DATASET_REPO = "teddyoas/cogitron-lexical-data"
DATASET_REVISION = "55b9f8e2cc4668cdc0459c06a1fed766276cf034"
DATASET_DIR = "versions/quality-v3/lexical_examples_cc_by_4.0"
MAX_SOURCE_LENGTH = 128
MAX_TARGET_LENGTH = 96


def _percentiles(values: list[int]) -> dict[str, int | float]:
    if not values:
        return {"min": 0, "p50": 0, "p90": 0, "p95": 0, "p99": 0, "max": 0}
    ordered = sorted(values)

    def pick(q: float) -> int:
        return ordered[min(len(ordered) - 1, int((len(ordered) - 1) * q))]

    return {
        "min": ordered[0], "p50": pick(0.50), "p90": pick(0.90),
        "p95": pick(0.95), "p99": pick(0.99), "max": ordered[-1],
    }


def audit_split(path: str | Path, tokenizer: Any, split: str) -> dict[str, Any]:
    eligible = empty_prompt = empty_response = ineligible = malformed = 0
    prompt_lengths: list[int] = []
    response_lengths: list[int] = []
    pair_counts: Counter[tuple[str, str]] = Counter()
    prompt_counts: Counter[str] = Counter()
    response_counts: Counter[str] = Counter()
    samples: list[dict[str, str]] = []

    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                malformed += 1
                continue
            if not row.get("training_eligible", False):
                ineligible += 1
                continue
            prompt = str(row.get("prompt", "")).strip()
            response = str(row.get("response", "")).strip()
            if not prompt:
                empty_prompt += 1
                continue
            if not response:
                empty_response += 1
                continue
            eligible += 1
            source_ids = tokenizer.encode(prompt, add_special_tokens=False)
            target_ids = tokenizer.encode(response, add_special_tokens=False)
            prompt_lengths.append(len(source_ids))
            response_lengths.append(len(target_ids))
            pair_counts[(prompt, response)] += 1
            prompt_counts[prompt] += 1
            response_counts[response] += 1
            if len(samples) < 12:
                samples.append({
                    "prompt": prompt[:300],
                    "response": response[:300],
                    "source_tokens": str(len(source_ids)),
                    "response_tokens": str(len(target_ids)),
                })

    duplicated_pair_rows = sum(count - 1 for count in pair_counts.values() if count > 1)
    duplicated_prompt_rows = sum(count - 1 for count in prompt_counts.values() if count > 1)
    duplicated_response_rows = sum(count - 1 for count in response_counts.values() if count > 1)
    return {
        "split": split,
        "file": str(path),
        "eligible_pairs": eligible,
        "ineligible_rows": ineligible,
        "empty_prompt_rows": empty_prompt,
        "empty_response_rows": empty_response,
        "malformed_json_rows": malformed,
        "unique_prompts": len(prompt_counts),
        "unique_responses": len(response_counts),
        "unique_prompt_response_pairs": len(pair_counts),
        "duplicate_pair_rows": duplicated_pair_rows,
        "duplicate_prompt_rows": duplicated_prompt_rows,
        "duplicate_response_rows": duplicated_response_rows,
        "source_token_lengths": _percentiles(prompt_lengths),
        "response_token_lengths": _percentiles(response_lengths),
        "source_truncated_at_128": sum(n > MAX_SOURCE_LENGTH for n in prompt_lengths),
        "response_truncated_at_95_before_eos": sum(n >= MAX_TARGET_LENGTH for n in response_lengths),
        "responses_one_token_or_less": sum(n <= 1 for n in response_lengths),
        "responses_over_95_tokens": sum(n > MAX_TARGET_LENGTH - 1 for n in response_lengths),
        "sample_pairs": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="v4_data_audit.json")
    parser.add_argument("--tokenizer", default="gpt2")
    args = parser.parse_args()
    token = os.environ.get("HF_TOKEN")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, token=token)
    reports = []
    for split in ("train", "validation"):
        path = hf_hub_download(
            repo_id=DATASET_REPO,
            repo_type="dataset",
            filename=f"{DATASET_DIR}/{split}.jsonl",
            revision=DATASET_REVISION,
            token=token,
        )
        reports.append(audit_split(path, tokenizer, split))
    result = {
        "dataset": DATASET_REPO,
        "dataset_revision": DATASET_REVISION,
        "tokenizer": args.tokenizer,
        "max_source_length": MAX_SOURCE_LENGTH,
        "max_target_length_including_eos": MAX_TARGET_LENGTH,
        "splits": reports,
        "notes": [
            "Only train and validation were inspected; the held-out test split was not opened.",
            "Token lengths use the GPT-2 tokenizer before adding Cogitron PAD or EOS.",
            "Truncation counts identify examples affected by current length limits.",
        ],
    }
    Path(args.output).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
