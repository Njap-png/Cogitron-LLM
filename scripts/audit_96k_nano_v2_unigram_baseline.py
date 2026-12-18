"""CPU-only unigram baseline audit for the 96K Nano V2 experiment.

Uses the exact V2 train/validation reservoir samples and target preprocessing.
No model training, no Modal/GPU, and no held-out test access.
"""
from __future__ import annotations

import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
import tempfile

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from cogitron.data.tokenizer import CogitronTokenizer

MODEL_REPO = "teddyoas/Cogitron-Lexical-v1"
DATASET_REPO = "teddyoas/cogitron-lexical-data"
REVISION = "55b9f8e2cc4668cdc0459c06a1fed766276cf034"
DATA_DIR = "versions/quality-v3/lexical_examples_cc_by_4.0"
TOKENIZER_DIR = "tokenizers/cogitron-bpe-96k"
TRAIN_N, VAL_N = 8000, 1000
TRAIN_SEED, VAL_SEED = 20261221, 20261222
REPORT_PATH = "diagnostics/96k-nano-generalization-v2-learning-diagnosis/unigram_baseline.json"


def sample_rows(path: str, n: int, seed: int):
    rng, selected, seen = random.Random(seed), [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            prompt, response = str(row.get("prompt", "")).strip(), str(row.get("response", "")).strip()
            if not row.get("training_eligible", False) or not prompt or not response:
                continue
            seen += 1
            item = (prompt, response)
            if len(selected) < n:
                selected.append(item)
            else:
                j = rng.randrange(seen)
                if j < n:
                    selected[j] = item
    if len(selected) != n:
        raise RuntimeError(f"Expected {n} rows, got {len(selected)}")
    return selected, seen


def encode_targets(rows, tokenizer, max_len=255):
    return [tokenizer.encode(response)[:max_len] + [int(tokenizer.eos_token_id)]
            for _, response in rows]


def evaluate(train_targets, eval_targets, vocab_size):
    global_counts = Counter(t for seq in train_targets for t in seq)
    total_train = sum(global_counts.values())
    global_majority = global_counts.most_common(1)[0][0]
    position_counts = defaultdict(Counter)
    for seq in train_targets:
        for pos, token in enumerate(seq):
            position_counts[pos][token] += 1

    total = correct_global = correct_position = 0
    global_nll = position_nll = 0.0
    alpha = 0.1
    global_den = total_train + alpha * vocab_size
    position_den = {}
    for pos, counts in position_counts.items():
        position_den[pos] = sum(counts.values()) + alpha * vocab_size

    position_report = defaultdict(lambda: {"tokens": 0, "global_correct": 0,
                                             "position_correct": 0})
    eval_counts = Counter(t for seq in eval_targets for t in seq)
    for seq in eval_targets:
        for pos, token in enumerate(seq):
            total += 1
            correct_global += int(token == global_majority)
            pc = position_counts[pos].most_common(1)[0][0] if pos in position_counts else global_majority
            correct_position += int(token == pc)
            global_nll -= __import__("math").log((global_counts[token] + alpha) / global_den)
            pcounts = position_counts[pos]
            position_nll -= __import__("math").log((pcounts[token] + alpha) / position_den.get(pos, global_den))
            item = position_report[pos]
            item["tokens"] += 1
            item["global_correct"] += int(token == global_majority)
            item["position_correct"] += int(token == pc)

    return {
        "tokens": total,
        "global_unigram_accuracy": correct_global / max(total, 1),
        "position_unigram_accuracy": correct_position / max(total, 1),
        "global_unigram_smoothed_loss": global_nll / max(total, 1),
        "position_unigram_smoothed_loss": position_nll / max(total, 1),
        "global_majority_token_id": global_majority,
        "global_majority_train_share": global_counts[global_majority] / max(total_train, 1),
        "top_20_train_tokens": [
            {"token_id": int(t), "train_count": int(c), "train_share": c / max(total_train, 1)}
            for t, c in global_counts.most_common(20)
        ],
        "position_metrics_first_12": {
            str(pos): {
                "tokens": x["tokens"],
                "global_unigram_accuracy": x["global_correct"] / max(x["tokens"], 1),
                "position_unigram_accuracy": x["position_correct"] / max(x["tokens"], 1),
                "train_majority_token_id": position_counts[pos].most_common(1)[0][0],
                "train_majority_share": position_counts[pos].most_common(1)[0][1] / sum(position_counts[pos].values()),
            }
            for pos, x in sorted(position_report.items()) if pos < 12
        },
        "top_20_validation_tokens": [
            {"token_id": int(t), "validation_count": int(c), "validation_share": c / max(total, 1)}
            for t, c in eval_counts.most_common(20)
        ],
    }


def main():
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN must be loaded from Colab Secrets")
    tokenizer_root = Path(snapshot_download(
        repo_id=MODEL_REPO, repo_type="model",
        allow_patterns=[f"{TOKENIZER_DIR}/*"], token=token,
    ))
    tokenizer = CogitronTokenizer.load(tokenizer_root / TOKENIZER_DIR)
    train_file = hf_hub_download(repo_id=DATASET_REPO, repo_type="dataset",
        filename=f"{DATA_DIR}/train.jsonl", revision=REVISION, token=token)
    val_file = hf_hub_download(repo_id=DATASET_REPO, repo_type="dataset",
        filename=f"{DATA_DIR}/validation.jsonl", revision=REVISION, token=token)
    train_rows, train_seen = sample_rows(train_file, TRAIN_N, TRAIN_SEED)
    val_rows, val_seen = sample_rows(val_file, VAL_N, VAL_SEED)
    train_targets = encode_targets(train_rows, tokenizer)
    val_targets = encode_targets(val_rows, tokenizer)
    report = {
        "experiment": "Cogitron 96K Nano V2 CPU unigram baseline audit",
        "device": "CPU", "gpu_compute_used": False, "test_split_accessed": False,
        "dataset_revision": REVISION, "train_sample_size": len(train_rows),
        "validation_sample_size": len(val_rows),
        "train_eligible_rows_scanned": train_seen,
        "validation_eligible_rows_scanned": val_seen,
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "eos_token_id": int(tokenizer.eos_token_id),
        "train_vs_train": evaluate(train_targets, train_targets, tokenizer.vocab_size),
        "train_vs_validation": evaluate(train_targets, val_targets, tokenizer.vocab_size),
    }
    local = Path("/tmp/cogitron_v2_unigram_baseline.json")
    local.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    HfApi(token=token).upload_file(path_or_fileobj=str(local), path_in_repo=REPORT_PATH,
        repo_id=MODEL_REPO, repo_type="model",
        commit_message="Upload CPU-only V2 unigram baseline audit")
    print("UNIGRAM_AUDIT_COMPLETE " + json.dumps({
        "train_global_accuracy": report["train_vs_train"]["global_unigram_accuracy"],
        "train_position_accuracy": report["train_vs_train"]["position_unigram_accuracy"],
        "validation_global_accuracy": report["train_vs_validation"]["global_unigram_accuracy"],
        "validation_position_accuracy": report["train_vs_validation"]["position_unigram_accuracy"],
        "validation_global_loss": report["train_vs_validation"]["global_unigram_smoothed_loss"],
        "validation_position_loss": report["train_vs_validation"]["position_unigram_smoothed_loss"],
        "uploaded": REPORT_PATH,
    }, separators=(",", ":")))


if __name__ == "__main__":
    main()
