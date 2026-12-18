"""CPU-only diagnosis of tokenizer coverage and supervised task balance.

Inspects only the pinned train and validation splits. The held-out test split is
never downloaded or opened.

Usage:
  HF_TOKEN=... python scripts/audit_supervised_tokenizer.py --output tokenizer_diagnostic.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

DATASET_REPO = "teddyoas/cogitron-lexical-data"
DATASET_REVISION = "55b9f8e2cc4668cdc0459c06a1fed766276cf034"
DATASET_DIR = "versions/quality-v3/lexical_examples_cc_by_4.0"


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


def _task_family(prompt: str) -> str:
    value = prompt.lower().strip()
    if "synonym" in value:
        return "synonyms"
    if "antonym" in value:
        return "antonyms"
    if "source example" in value or "example illustrates" in value:
        return "example_generation"
    if "what does the word" in value or "what is the meaning" in value:
        return "definition"
    if "use " in value and ("sentence" in value or "context" in value):
        return "sentence_generation"
    if "translate" in value or "translation" in value:
        return "translation"
    return "other"


def _template(prompt: str) -> str:
    value = prompt.lower().strip()
    value = re.sub(r"(['\"]).*?\\1", "<term>", value)
    value = re.sub(r"\\b\\d+\\b", "<number>", value)
    return " ".join(value.split())[:240]


def audit_split(path: str | Path, tokenizer: Any, split: str) -> dict[str, Any]:
    eligible = ineligible = empty = malformed = 0
    source_lengths: list[int] = []
    target_lengths: list[int] = []
    family_counts: Counter[str] = Counter()
    template_counts: dict[str, Counter[str]] = defaultdict(Counter)
    first_target_tokens: Counter[int] = Counter()
    target_tokens: Counter[int] = Counter()
    target_token_total = 0
    short_responses = 0

    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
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
            if not prompt or not response:
                empty += 1
                continue

            eligible += 1
            source_ids = tokenizer.encode(prompt, add_special_tokens=False)
            target_ids = tokenizer.encode(response, add_special_tokens=False)
            source_lengths.append(len(source_ids))
            target_lengths.append(len(target_ids))
            if len(target_ids) <= 1:
                short_responses += 1
            if target_ids:
                first_target_tokens[target_ids[0]] += 1
            target_tokens.update(target_ids)
            target_token_total += len(target_ids)

            family = _task_family(prompt)
            family_counts[family] += 1
            template_counts[family][_template(prompt)] += 1

    vocab_size = len(tokenizer)
    observed_types = len(target_tokens)
    top_1k = sum(count for _, count in target_tokens.most_common(1000))
    top_5k = sum(count for _, count in target_tokens.most_common(5000))
    top_first_tokens = [
        {
            "token_id": token_id,
            "token": tokenizer.decode([token_id], clean_up_tokenization_spaces=False),
            "count": count,
            "fraction": count / max(eligible, 1),
        }
        for token_id, count in first_target_tokens.most_common(25)
    ]
    top_target_tokens = [
        {
            "token_id": token_id,
            "token": tokenizer.decode([token_id], clean_up_tokenization_spaces=False),
            "count": count,
            "fraction_of_target_tokens": count / max(target_token_total, 1),
        }
        for token_id, count in target_tokens.most_common(25)
    ]
    families = {}
    for family, count in family_counts.most_common():
        families[family] = {
            "examples": count,
            "fraction": count / max(eligible, 1),
            "unique_prompt_templates": len(template_counts[family]),
            "top_templates": [
                {"template": template, "count": n}
                for template, n in template_counts[family].most_common(8)
            ],
        }

    return {
        "split": split,
        "eligible_pairs": eligible,
        "ineligible_rows": ineligible,
        "empty_rows": empty,
        "malformed_json_rows": malformed,
        "source_token_lengths": _percentiles(source_lengths),
        "response_token_lengths": _percentiles(target_lengths),
        "responses_one_token_or_less": short_responses,
        "target_token_total": target_token_total,
        "distinct_target_token_ids": observed_types,
        "tokenizer_vocab_size": vocab_size,
        "distinct_target_token_fraction_of_vocab": observed_types / max(vocab_size, 1),
        "target_token_mass_in_top_1000_ids": top_1k / max(target_token_total, 1),
        "target_token_mass_in_top_5000_ids": top_5k / max(target_token_total, 1),
        "task_families": families,
        "most_common_first_response_tokens": top_first_tokens,
        "most_common_response_tokens": top_target_tokens,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="tokenizer_diagnostic.json")
    parser.add_argument("--tokenizer", default="gpt2")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN must be provided through the environment")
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
        "tokenizer_vocab_size": len(tokenizer),
        "heldout_test_touched": False,
        "splits": reports,
        "interpretation": [
            "A large tokenizer vocabulary with few observed target token IDs indicates sparse output supervision.",
            "A concentrated first-response-token distribution can encourage generic early outputs.",
            "Task-family imbalance or many prompt templates can make a small random subset unrepresentative.",
            "These are descriptive statistics, not proof of a model failure mechanism.",
        ],
    }
    output = Path(args.output)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
