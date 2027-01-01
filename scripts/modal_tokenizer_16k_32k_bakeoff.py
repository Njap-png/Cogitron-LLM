"""Train and compare 16K/32K Cogitron BPE tokenizers against the existing 96K baseline.

Tokenizer training uses only the pinned training split. Validation is measurement-only.
The held-out test split is never downloaded or read. No model training is performed.
"""
from __future__ import annotations

import json
import math
import os
import random
import re
from collections import Counter
from pathlib import Path

import modal

APP = "cogitron-tokenizer-16k-32k-bakeoff"
DATASET_REPO = "teddyoas/cogitron-lexical-data"
DATASET_REVISION = "55b9f8e2cc4668cdc0459c06a1fed766276cf034"
DATASET_DIR = "versions/quality-v3/lexical_examples_cc_by_4.0"
MODEL_REPO = "teddyoas/Cogitron-Lexical-v1"
BASELINE_PATH = "tokenizers/cogitron-bpe-96k"
OUTPUT_ROOT = "tokenizers"
REPORT_PATH = "diagnostics/tokenizer-16k-32k-bakeoff/report.json"
SPECIAL_TOKENS = [
    "<|endoftext|>",
    "<|task_definition|>",
    "<|task_synonyms|>",
    "<|task_antonyms|>",
    "<|task_example|>",
]
VOCAB_SIZES = (16000, 32000)
EXPECTED_TRAIN = 396103
EXPECTED_VALIDATION = 21252

app = modal.App(APP)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.5", "numpy>=1.24", "datasets>=2.16",
        "tokenizers==0.22.1", "transformers==4.57.1",
        "huggingface_hub==0.36.0",
    )
    .env({"PYTHONPATH": "/root/src", "PYTHONUNBUFFERED": "1"})
    .add_local_dir("src", remote_path="/root/src", copy=True)
)


def read_rows(path: str):
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("training_eligible") is not True:
                continue
            prompt = str(row.get("prompt", "")).strip()
            response = str(row.get("response", "")).strip()
            if prompt and response:
                yield {"prompt": prompt, "response": response}


def training_texts(path: str):
    for row in read_rows(path):
        yield row["prompt"]
        yield row["response"]


def percentile(values, q):
    if not values:
        return 0
    ordered = sorted(values)
    return ordered[min(int((len(ordered) - 1) * q), len(ordered) - 1)]


def measure(path: str, tokenizer, split: str, progress_state: dict):
    prompt_lengths, response_lengths = [], []
    prompt_freq, target_freq = Counter(), Counter()
    rows = chars = tokens = 0
    for row in read_rows(path):
        pids = tokenizer.encode(row["prompt"])
        rids = tokenizer.encode(row["response"])
        prompt_lengths.append(len(pids))
        response_lengths.append(len(rids) + 1)
        prompt_freq.update(pids)
        target_freq.update(rids)
        target_freq[int(tokenizer.eos_token_id)] += 1
        chars += len(row["prompt"]) + len(row["response"])
        tokens += len(pids) + len(rids) + 1
        rows += 1
        progress_state["current"] += 1
        if progress_state["current"] % 2000 == 0:
            print(
                f"BAKEOFF_PROGRESS current={progress_state['current']} "
                f"total={progress_state['total']}", flush=True
            )
    rare = {}
    total_target = sum(target_freq.values())
    for threshold in (1, 2, 5, 10, 20, 100):
        types = sum(n <= threshold for n in target_freq.values())
        rare[f"frequency_le_{threshold}"] = {
            "types": types,
            "type_share": types / max(len(target_freq), 1),
            "token_count": sum(n for n in target_freq.values() if n <= threshold),
            "token_share": sum(n for n in target_freq.values() if n <= threshold) / max(total_target, 1),
        }
    progress_state["current"] += 0
    print("BAKEOFF_PROGRESS current={} total={}".format(progress_state["current"], progress_state["total"]), flush=True)
    return {
        "split": split,
        "eligible_pairs": rows,
        "prompt_tokens": sum(prompt_freq.values()),
        "response_tokens_including_eos": total_target,
        "total_prompt_response_tokens": tokens,
        "characters_per_token": chars / max(tokens, 1),
        "context_window_256": {
            "source_examples_over_limit": sum(x > 256 for x in prompt_lengths),
            "source_example_over_limit_rate": sum(x > 256 for x in prompt_lengths) / max(rows, 1),
            "target_examples_over_limit": sum(x > 256 for x in response_lengths),
            "target_example_over_limit_rate": sum(x > 256 for x in response_lengths) / max(rows, 1),
            "source_tokens_dropped_if_truncated": sum(max(0, x - 256) for x in prompt_lengths),
            "target_tokens_dropped_if_truncated": sum(max(0, x - 256) for x in response_lengths),
        },
        "unique_prompt_token_ids": len(prompt_freq),
        "unique_response_token_ids": len(target_freq),
        "prompt_token_lengths": {
            "mean": sum(prompt_lengths) / max(rows, 1),
            "p50": percentile(prompt_lengths, .50),
            "p90": percentile(prompt_lengths, .90),
            "p95": percentile(prompt_lengths, .95),
            "p99": percentile(prompt_lengths, .99),
            "max": max(prompt_lengths, default=0),
        },
        "response_token_lengths_including_eos": {
            "mean": sum(response_lengths) / max(rows, 1),
            "p50": percentile(response_lengths, .50),
            "p90": percentile(response_lengths, .90),
            "p95": percentile(response_lengths, .95),
            "p99": percentile(response_lengths, .99),
            "max": max(response_lengths, default=0),
        },
        "rare_response_token_frequency": rare,
        "_target_frequency": target_freq,
    }


def attach_validation_frequency(train_stats, val_stats):
    train_freq = train_stats["_target_frequency"]
    val_freq = val_stats["_target_frequency"]
    buckets = {
        "unseen": lambda n: n == 0,
        "1": lambda n: n == 1,
        "2-5": lambda n: 2 <= n <= 5,
        "6-20": lambda n: 6 <= n <= 20,
        "21-100": lambda n: 21 <= n <= 100,
        "101+": lambda n: n >= 101,
    }
    result = {}
    for name, predicate in buckets.items():
        ids = [tid for tid in val_freq if predicate(train_freq.get(tid, 0))]
        result[name] = {
            "validation_token_count": sum(val_freq[tid] for tid in ids),
            "validation_type_count": len(ids),
            "validation_token_share": sum(val_freq[tid] for tid in ids) / max(sum(val_freq.values()), 1),
        }
    val_stats["validation_types_by_training_frequency"] = result
    del train_stats["_target_frequency"]
    del val_stats["_target_frequency"]


@app.function(
    image=image, cpu=8, memory=16384, timeout=14400,
    secrets=[modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})],
)
def run_bakeoff() -> dict:
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from cogitron.data.tokenizer import CogitronTokenizer

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN missing")
    train_path = hf_hub_download(
        repo_id=DATASET_REPO, repo_type="dataset",
        filename=f"{DATASET_DIR}/train.jsonl",
        revision=DATASET_REVISION, token=token,
    )
    validation_path = hf_hub_download(
        repo_id=DATASET_REPO, repo_type="dataset",
        filename=f"{DATASET_DIR}/validation.jsonl",
        revision=DATASET_REVISION, token=token,
    )

    # Verify eligible row counts before any tokenizer training.
    train_count = sum(1 for _ in read_rows(train_path))
    validation_count = sum(1 for _ in read_rows(validation_path))
    if train_count != EXPECTED_TRAIN or validation_count != EXPECTED_VALIDATION:
        raise RuntimeError(
            f"Pinned corpus count changed: train={train_count}, validation={validation_count}"
        )

    work = Path("/tmp/cogitron-tokenizer-bakeoff")
    work.mkdir(parents=True, exist_ok=True)
    api = HfApi(token=token)
    base_snapshot = Path(snapshot_download(
        repo_id=MODEL_REPO, repo_type="model",
        allow_patterns=[f"{BASELINE_PATH}/*"], token=token,
    ))
    baseline = CogitronTokenizer.load(base_snapshot / BASELINE_PATH)
    if (baseline.vocab_size, baseline.eos_token_id, baseline.pad_token_id) != (96001, 0, 96000):
        raise RuntimeError("Existing 96K tokenizer contract mismatch")

    report = {
        "status": "running",
        "experiment": "Cogitron 16K vs 32K BPE tokenizer bake-off",
        "dataset_repo": DATASET_REPO,
        "dataset_revision": DATASET_REVISION,
        "training_examples": train_count,
        "validation_examples": validation_count,
        "tokenizer_training_texts": "prompt and response text from training_eligible train rows only",
        "special_tokens": SPECIAL_TOKENS,
        "validation_used_for_tokenizer_training": False,
        "test_split_accessed": False,
        "model_training_performed": False,
        "compute": "Modal CPU, 8 cores; byte-level BPE training is CPU-bound",
        "variants": {},
    }

    # One progress stream: three tokenizers x (train scan + validation scan).
    # Training iterator emits progress while the BPE trainer consumes text.
    expected_texts = train_count * 2
    total_progress = 7 * train_count + 3 * validation_count
    progress = {"current": 0, "total": total_progress}

    for vocab_size in VOCAB_SIZES:
        variant = f"cogitron-bpe-{vocab_size // 1000}k"
        output_dir = work / variant
        output_dir.mkdir(parents=True, exist_ok=True)

        def counted_training_texts():
            count = 0
            for text in training_texts(train_path):
                count += 1
                if count % 2000 == 0:
                    progress["current"] += 2000
                    print(
                        f"BAKEOFF_PROGRESS current={progress['current']} "
                        f"total={progress['total']}", flush=True
                    )
                yield text
            remainder = count % 2000
            progress["current"] += remainder
            print(
                f"BAKEOFF_PROGRESS current={progress['current']} "
                f"total={progress['total']}", flush=True
            )
            if count != expected_texts:
                raise RuntimeError(f"Tokenizer trainer consumed {count} texts, expected {expected_texts}")

        tokenizer = CogitronTokenizer.from_config(
            {
                "backend": "train_bpe",
                "train_vocab_size": vocab_size,
                "min_frequency": 2,
                "special_tokens": SPECIAL_TOKENS,
            },
            texts=counted_training_texts(),
        )
        pad_id = tokenizer.ensure_pad_token("<|pad|>")
        tokenizer.save(output_dir)
        reloaded = CogitronTokenizer.load(output_dir)
        if reloaded.vocab_size != vocab_size + 1:
            raise RuntimeError(
                f"{variant}: expected {vocab_size + 1} entries including PAD, got {reloaded.vocab_size}"
            )
        if reloaded.eos_token_id != 0 or reloaded.pad_token_id != vocab_size:
            raise RuntimeError(f"{variant}: EOS/PAD IDs are not stable")

        samples = [
            "Cogitron learns language from data.",
            "naïve café — 東京 — العربية — हिन्दी",
            "rareword𐍈🧠",
        ]
        round_trip = [
            {"input": sample, "decoded": reloaded.decode(reloaded.encode(sample)),
             "exact": reloaded.decode(reloaded.encode(sample)) == sample}
            for sample in samples
        ]
        if not all(x["exact"] for x in round_trip):
            raise RuntimeError(f"{variant}: Unicode round-trip failed")

        train_stats = measure(train_path, reloaded, "train", progress)
        val_stats = measure(validation_path, reloaded, "validation", progress)
        attach_validation_frequency(train_stats, val_stats)
        report["variants"][variant] = {
            "requested_vocab_size": vocab_size,
            "actual_vocab_size_including_pad": reloaded.vocab_size,
            "eos_token_id": reloaded.eos_token_id,
            "pad_token_id": pad_id,
            "unicode_round_trip": round_trip,
            "train": train_stats,
            "validation": val_stats,
            "artifact_path": f"{OUTPUT_ROOT}/{variant}",
        }

        # Publish tokenizer files; do not overwrite the 96K baseline.
        api.upload_folder(
            repo_id=MODEL_REPO, repo_type="model",
            folder_path=str(output_dir), path_in_repo=f"{OUTPUT_ROOT}/{variant}",
            commit_message=f"Add Cogitron {vocab_size // 1000}K BPE tokenizer candidate",
        )

    # Measure the existing 96K tokenizer with the identical full splits.
    baseline_train = measure(train_path, baseline, "train", progress)
    baseline_val = measure(validation_path, baseline, "validation", progress)
    attach_validation_frequency(baseline_train, baseline_val)
    report["variants"]["cogitron-bpe-96k"] = {
        "requested_vocab_size": 96000,
        "actual_vocab_size_including_pad": baseline.vocab_size,
        "eos_token_id": baseline.eos_token_id,
        "pad_token_id": baseline.pad_token_id,
        "train": baseline_train,
        "validation": baseline_val,
        "artifact_path": BASELINE_PATH,
    }

    report["comparison_summary"] = {
        name: {
            "actual_vocab_size_including_pad": values["actual_vocab_size_including_pad"],
            "train_unique_target_token_ids": values["train"]["unique_response_token_ids"],
            "validation_unique_target_token_ids": values["validation"]["unique_response_token_ids"],
            "train_mean_response_tokens": values["train"]["response_token_lengths_including_eos"]["mean"],
            "validation_mean_response_tokens": values["validation"]["response_token_lengths_including_eos"]["mean"],
            "validation_target_over_256_rate": values["validation"]["context_window_256"]["target_example_over_limit_rate"],
            "rare_target_type_share_le_5": values["train"]["rare_response_token_frequency"]["frequency_le_5"]["type_share"],
            "validation_frequency_buckets": values["validation"]["validation_types_by_training_frequency"],
        }
        for name, values in report["variants"].items()
    }
    report["status"] = "completed"
    report["notes"] = [
        "16K and 32K BPE tokenizers were trained from training_eligible prompt and response text in the pinned train split only.",
        "Validation was used only for post-training measurement and never for tokenizer training.",
        "The 96K tokenizer was measured as the baseline and was not modified.",
        "No model checkpoint was loaded, initialized, or trained.",
        "The held-out test split was never downloaded or read.",
    ]
    report_file = work / "report.json"
    report_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    api.upload_file(
        path_or_fileobj=str(report_file), path_in_repo=REPORT_PATH,
        repo_id=MODEL_REPO, repo_type="model",
        commit_message="Add 16K vs 32K tokenizer bake-off report",
    )
    print(json.dumps({
        "status": "completed",
        "training_examples": train_count,
        "validation_examples": validation_count,
        "variants": list(report["variants"]),
        "report": REPORT_PATH,
        "test_split_accessed": False,
        "model_training_performed": False,
    }, indent=2), flush=True)
    return report


@app.local_entrypoint()
def main():
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("Set HF_TOKEN from Colab Secrets")
    result = run_bakeoff.remote()
    print(json.dumps({
        "status": result["status"],
        "report": REPORT_PATH,
        "variants": list(result["variants"]),
        "test_split_accessed": False,
        "model_training_performed": False,
    }, indent=2), flush=True)
