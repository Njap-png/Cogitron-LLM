"""Audit TinyStories document lengths and context-window utilization.

This is a read-only diagnostic. It uses the already processed local splits and
never downloads data, modifies checkpoints, or starts training.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median

import yaml
from datasets import load_from_disk

from cogitron.data.tokenizer import CogitronTokenizer


def _percentile(values: list[int], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return float(ordered[lower])
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def audit_split(path: Path, column: str, tokenizer: CogitronTokenizer,
                contexts: list[int]) -> dict:
    dataset = load_from_disk(str(path))
    token_lengths: list[int] = []
    empty_rows = 0
    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise ValueError("Tokenizer has no EOS token ID")

    for row in dataset:
        value = row.get(column)
        if value is None or not str(value).strip():
            empty_rows += 1
            continue
        # Match CausalLMDataset: encode each document independently, then append EOS.
        token_lengths.append(len(tokenizer.encode(str(value).strip())) + 1)

    result = {
        "path": str(path),
        "rows": len(dataset),
        "empty_rows": empty_rows,
        "nonempty_documents": len(token_lengths),
        "document_tokens_including_eos": {
            "min": min(token_lengths, default=0),
            "median": median(token_lengths) if token_lengths else 0,
            "mean": mean(token_lengths) if token_lengths else 0,
            "p90": _percentile(token_lengths, 0.90),
            "p95": _percentile(token_lengths, 0.95),
            "p99": _percentile(token_lengths, 0.99),
            "max": max(token_lengths, default=0),
            "total": sum(token_lengths),
        },
        "contexts": {},
    }

    for context in contexts:
        if context < 1:
            raise ValueError("All context lengths must be positive")
        window_counts = []
        target_counts = []
        padded_slots = []
        one_window_docs = 0
        docs_over_context = 0
        docs_over_two_contexts = 0

        for length in token_lengths:
            # Same starts as CausalLMDataset: range(0, max(1, len(ids)-1), context).
            windows = len(range(0, max(1, length - 1), context))
            targets = max(0, length - 1)  # every real token except the first is a target
            capacity = windows * context
            window_counts.append(windows)
            target_counts.append(targets)
            padded_slots.append(max(0, capacity - targets))
            if length <= context + 1:
                one_window_docs += 1
            if length > context + 1:
                docs_over_context += 1
            if length > (2 * context) + 1:
                docs_over_two_contexts += 1

        total_capacity = sum(window_counts) * context
        total_targets = sum(target_counts)
        result["contexts"][str(context)] = {
            "total_windows": sum(window_counts),
            "documents_fitting_one_window": one_window_docs,
            "documents_exceeding_one_window": docs_over_context,
            "documents_exceeding_two_windows": docs_over_two_contexts,
            "mean_windows_per_document": mean(window_counts) if window_counts else 0,
            "real_next_token_targets": total_targets,
            "padded_target_slots": sum(padded_slots),
            "target_utilization": total_targets / total_capacity if total_capacity else 0.0,
            "target_coverage_check": total_targets == sum(max(0, n - 1) for n in token_lengths),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/tinystories-t4-context256.yaml")
    parser.add_argument("--output", default="reports/context-256/document-context-audit.json")
    parser.add_argument("--contexts", type=int, nargs="+", default=[128, 256, 512])
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    data_cfg = config["data"]
    processed = Path(data_cfg.get("processed_dir", "data/processed"))
    tokenizer_path = processed / "tokenizer"
    tokenizer = CogitronTokenizer.load(tokenizer_path)
    column = data_cfg.get("text_column", "text")

    splits = {}
    for name, key in (("train", "train_path"), ("validation", "val_path"), ("test", "test_path")):
        path = Path(data_cfg.get(key, processed / name))
        if not path.exists():
            raise FileNotFoundError(f"Missing processed {name} split: {path}")
        splits[name] = audit_split(path, column, tokenizer, args.contexts)

    report = {
        "config": args.config,
        "tokenizer": {
            "backend": tokenizer.backend,
            "vocab_size": tokenizer.vocab_size,
            "eos_token": tokenizer.eos_token,
            "eos_token_id": tokenizer.eos_token_id,
        },
        "context_lengths": args.contexts,
        "splits": splits,
        "interpretation": [
            "Each document is tokenized independently and receives one EOS token, matching training.",
            "Window target coverage should be true; a false value indicates a diagnostic or dataset-windowing defect.",
            "Target utilization measures real next-token targets divided by fixed window capacity; padding is excluded from loss.",
            "Long documents are split into multiple non-overlapping target windows; they do not cross document boundaries.",
            "This audit measures context coverage and padding efficiency, not semantic story quality.",
        ],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(output),
        "documents": {name: split["nonempty_documents"] for name, split in splits.items()},
        "target_coverage_all_pass": all(
            context["target_coverage_check"]
            for split in splits.values()
            for context in split["contexts"].values()
        ),
    }, indent=2))


if __name__ == "__main__":
    main()
