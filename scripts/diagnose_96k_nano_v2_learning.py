"""CPU-only train/validation learning diagnosis for the 96K Nano V2 checkpoint.

Uses the exact V2 reservoir samples (8,000 train / 1,000 validation), computes
first-token, position-bucket, EOS and task-family metrics, then checks a small
greedy-generation sample. Never trains, uses Modal/GPU, or accesses test data.
"""
from __future__ import annotations

import json
import os
import random
import sys
import tempfile
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from cogitron.data.seq2seq_pairs import (
    PromptResponseCollator,
    PromptResponseDataset,
    task_family,
)
from cogitron.data.tokenizer import CogitronTokenizer
from cogitron.model.seq2seq import CogitronSeq2Seq

MODEL_REPO = "teddyoas/Cogitron-Lexical-v1"
DATASET_REPO = "teddyoas/cogitron-lexical-data"
DATASET_REVISION = "55b9f8e2cc4668cdc0459c06a1fed766276cf034"
DATASET_DIR = "versions/quality-v3/lexical_examples_cc_by_4.0"
TOKENIZER_PATH = "tokenizers/cogitron-bpe-96k"
CHECKPOINT_PATH = "experiments/96k-nano-generalization-v2/model_weights.pt"
TRAIN_SAMPLE_SIZE = 8000
VALIDATION_SAMPLE_SIZE = 1000
TRAIN_SEED = 20261221
VALIDATION_SEED = 20261222
REPORT_PATH = "diagnostics/96k-nano-generalization-v2-learning-diagnosis/learning_diagnosis.json"
POSITION_BUCKETS = ((0, 1, "first"), (1, 2, "second"), (2, 4, "third_fourth"),
                    (4, 8, "fifth_to_eighth"), (8, 10**9, "ninth_plus"))


def reservoir_jsonl(path: str, sample_size: int, seed: int) -> tuple[list[dict], int]:
    rng = random.Random(seed)
    selected: list[dict] = []
    seen = 0
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            prompt = str(row.get("prompt", "")).strip()
            response = str(row.get("response", "")).strip()
            if not row.get("training_eligible", False) or not prompt or not response:
                continue
            seen += 1
            item = {"prompt": prompt, "response": response, "training_eligible": True}
            if len(selected) < sample_size:
                selected.append(item)
            else:
                index = rng.randrange(seen)
                if index < sample_size:
                    selected[index] = item
    if len(selected) != sample_size:
        raise RuntimeError(f"Expected {sample_size} rows from {path}; found {len(selected)}")
    return selected, seen


def normalize(value: str) -> str:
    return " ".join(value.casefold().split())


def score_dataset(model, loader, device, split_name: str, eos_id: int) -> dict:
    total_loss = total_correct = total_tokens = 0.0
    first_correct = first_count = 0
    eos_tp = eos_fp = eos_fn = 0
    eos_first_predictions = 0
    family_stats: dict[str, dict[str, float]] = {}
    position_stats = {
        name: {"correct": 0, "tokens": 0}
        for _, _, name in POSITION_BUCKETS
    }
    model.eval()
    progress = tqdm(loader, desc=split_name, unit="batch", dynamic_ncols=True,
                    leave=True, file=sys.stdout)
    with torch.inference_mode():
        for batch in progress:
            families = batch["task_family"]
            result = model(
                batch["input_ids"], batch["decoder_input_ids"],
                batch["attention_mask"], batch["decoder_attention_mask"],
            )
            logits = result["logits"].float()
            labels = batch["labels"]
            valid = labels.ne(-100)
            predictions = logits.argmax(-1)
            token_losses = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1), ignore_index=-100, reduction="none",
            ).view_as(labels)
            correct = predictions.eq(labels) & valid
            actual_eos = labels.eq(eos_id) & valid
            predicted_eos = predictions.eq(eos_id) & valid
            total_loss += float(token_losses.sum())
            total_correct += int(correct.sum())
            total_tokens += int(valid.sum())
            eos_tp += int((predicted_eos & actual_eos).sum())
            eos_fp += int((predicted_eos & ~actual_eos).sum())
            eos_fn += int((~predicted_eos & actual_eos).sum())
            eos_first_predictions += int(predicted_eos[:, 0].sum())
            if labels.size(1):
                first_valid = valid[:, 0]
                first_count += int(first_valid.sum())
                first_correct += int((correct[:, 0] & first_valid).sum())

            for start, end, name in POSITION_BUCKETS:
                mask = valid[:, start:min(end, valid.size(1))]
                hit = correct[:, start:min(end, valid.size(1))]
                position_stats[name]["tokens"] += int(mask.sum())
                position_stats[name]["correct"] += int(hit.sum())

            for i, family in enumerate(families):
                stats = family_stats.setdefault(
                    family, {"loss_sum": 0.0, "correct": 0, "tokens": 0,
                             "eos_tp": 0, "eos_fp": 0, "eos_fn": 0},
                )
                row_valid = valid[i]
                stats["loss_sum"] += float(token_losses[i][row_valid].sum())
                stats["correct"] += int(correct[i].sum())
                stats["tokens"] += int(row_valid.sum())
                stats["eos_tp"] += int((predicted_eos[i] & actual_eos[i]).sum())
                stats["eos_fp"] += int((predicted_eos[i] & ~actual_eos[i]).sum())
                stats["eos_fn"] += int((~predicted_eos[i] & actual_eos[i]).sum())

    def eos_scores(tp, fp, fn):
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        return {"precision": precision, "recall": recall,
                "f1": 2 * precision * recall / max(precision + recall, 1e-12)}

    family_report = {}
    for family, stats in sorted(family_stats.items()):
        count = stats["tokens"]
        family_report[family] = {
            "loss": stats["loss_sum"] / max(count, 1),
            "token_accuracy": stats["correct"] / max(count, 1),
            "tokens": count,
            "eos": eos_scores(stats["eos_tp"], stats["eos_fp"], stats["eos_fn"]),
        }
    position_report = {
        name: {
            "token_accuracy": stats["correct"] / max(stats["tokens"], 1),
            "tokens": stats["tokens"],
        }
        for name, stats in position_stats.items()
    }
    return {
        "response_loss": total_loss / max(total_tokens, 1),
        "token_accuracy": total_correct / max(total_tokens, 1),
        "first_token_accuracy": first_correct / max(first_count, 1),
        "valid_target_tokens": int(total_tokens),
        "eos": eos_scores(eos_tp, eos_fp, eos_fn),
        "eos_predicted_at_first_target_position": eos_first_predictions,
        "position_buckets": position_report,
        "task_family_metrics": family_report,
    }


def generate_samples(model, tokenizer, rows, start_id, eos_id, pad_id, count=16):
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(task_family(row["prompt"]), []).append(row)
    selected = []
    for family in sorted(grouped):
        selected.extend(grouped[family][:4])
    selected = selected[:count]
    results = []
    model.eval()
    for row in tqdm(selected, desc="GREEDY SAMPLES", unit="prompt",
                    dynamic_ncols=True, leave=True, file=sys.stdout):
        source_ids = tokenizer.encode(row["prompt"])[:model.max_source_length]
        source = torch.tensor([source_ids], dtype=torch.long)
        source_mask = torch.ones_like(source, dtype=torch.bool)
        generated = [int(start_id)]
        termination = "max_length"
        with torch.inference_mode():
            memory, _ = model.encode(source, source_mask)
            for _ in range(min(model.max_target_length, 96)):
                decoder = torch.tensor([generated], dtype=torch.long)
                decoder_mask = torch.ones_like(decoder, dtype=torch.bool)
                logits, _ = model.decode(decoder, memory, source_mask, decoder_mask)
                next_id = int(logits[0, -1].argmax())
                if next_id == eos_id:
                    termination = "eos"
                    break
                if next_id == pad_id:
                    termination = "pad"
                    break
                generated.append(next_id)
        answer = tokenizer.decode(generated[1:]).strip()
        results.append({
            "task_family": task_family(row["prompt"]),
            "prompt": row["prompt"],
            "reference": row["response"],
            "generated": answer,
            "generated_tokens": len(generated) - 1,
            "termination": termination,
            "exact_match": normalize(answer) == normalize(row["response"]),
        })
    return results


def main() -> None:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN must be loaded from Colab Secrets")
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    from huggingface_hub.utils import disable_progress_bars
    disable_progress_bars()
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    device = torch.device("cpu")

    tokenizer_root = Path(snapshot_download(
        repo_id=MODEL_REPO, repo_type="model",
        allow_patterns=[f"{TOKENIZER_PATH}/*"], token=token,
    ))
    tokenizer = CogitronTokenizer.load(tokenizer_root / TOKENIZER_PATH)
    eos_id, pad_id = int(tokenizer.eos_token_id), int(tokenizer.pad_token_id)
    if tokenizer.vocab_size != 96001 or eos_id != 0 or pad_id != 96000:
        raise RuntimeError("Downloaded tokenizer does not match the 96K contract")

    checkpoint_file = hf_hub_download(
        repo_id=MODEL_REPO, repo_type="model", filename=CHECKPOINT_PATH, token=token,
    )
    checkpoint = torch.load(checkpoint_file, map_location="cpu", weights_only=False)
    model = CogitronSeq2Seq(checkpoint["model_cfg"]).to(device).eval()
    model.load_state_dict(checkpoint["model_state"])

    train_file = hf_hub_download(
        repo_id=DATASET_REPO, repo_type="dataset",
        filename=f"{DATASET_DIR}/train.jsonl", revision=DATASET_REVISION, token=token,
    )
    validation_file = hf_hub_download(
        repo_id=DATASET_REPO, repo_type="dataset",
        filename=f"{DATASET_DIR}/validation.jsonl", revision=DATASET_REVISION, token=token,
    )
    train_rows, train_seen = reservoir_jsonl(train_file, TRAIN_SAMPLE_SIZE, TRAIN_SEED)
    validation_rows, validation_seen = reservoir_jsonl(
        validation_file, VALIDATION_SAMPLE_SIZE, VALIDATION_SEED,
    )
    collator = PromptResponseCollator(
        pad_token_id=pad_id,
        decoder_start_token_id=int(checkpoint["decoder_start_token_id"]),
    )

    with tempfile.TemporaryDirectory(prefix="cogitron-v2-learning-diagnosis-") as temp:
        train_path = Path(temp) / "train.jsonl"
        val_path = Path(temp) / "validation.jsonl"
        train_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train_rows), encoding="utf-8")
        val_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in validation_rows), encoding="utf-8")
        train_set = PromptResponseDataset(
            str(train_path), tokenizer, max_source_length=model.max_source_length,
            max_target_length=model.max_target_length,
        )
        val_set = PromptResponseDataset(
            str(val_path), tokenizer, max_source_length=model.max_source_length,
            max_target_length=model.max_target_length,
        )
        train_loader = DataLoader(train_set, batch_size=16, shuffle=False, collate_fn=collator)
        val_loader = DataLoader(val_set, batch_size=16, shuffle=False, collate_fn=collator)
        train_metrics = score_dataset(model, train_loader, device, "TRAIN", eos_id)
        validation_metrics = score_dataset(model, val_loader, device, "VALIDATION", eos_id)

    generations = generate_samples(
        model, tokenizer, validation_rows, int(checkpoint["decoder_start_token_id"]),
        eos_id, pad_id, count=16,
    )
    train_families = Counter(task_family(row["prompt"]) for row in train_rows)
    val_families = Counter(task_family(row["prompt"]) for row in validation_rows)
    report = {
        "experiment": "Cogitron 96K Nano V2 train-versus-validation learning diagnosis",
        "checkpoint": f"{MODEL_REPO}/{CHECKPOINT_PATH}",
        "dataset_repo": DATASET_REPO,
        "dataset_revision": DATASET_REVISION,
        "train_sample_size": len(train_rows),
        "train_eligible_rows_scanned": train_seen,
        "train_sampling_seed": TRAIN_SEED,
        "validation_sample_size": len(validation_rows),
        "validation_eligible_rows_scanned": validation_seen,
        "validation_sampling_seed": VALIDATION_SEED,
        "test_split_accessed": False,
        "device": "CPU",
        "gpu_compute_used": False,
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "eos_token_id": eos_id,
        "pad_token_id": pad_id,
        "decoder_start_token_id": int(checkpoint["decoder_start_token_id"]),
        "train_task_family_counts": dict(train_families),
        "validation_task_family_counts": dict(val_families),
        "train_metrics": train_metrics,
        "validation_metrics": validation_metrics,
        "generalization_gap": {
            "loss_validation_minus_train": validation_metrics["response_loss"] - train_metrics["response_loss"],
            "accuracy_train_minus_validation": train_metrics["token_accuracy"] - validation_metrics["token_accuracy"],
        },
        "generation_sample_count": len(generations),
        "generation_exact_matches": sum(item["exact_match"] for item in generations),
        "generation_termination_counts": dict(Counter(item["termination"] for item in generations)),
        "generation_unique_answers": len({normalize(item["generated"]) for item in generations}),
        "generations": generations,
        "interpretation_note": (
            "Train/validation comparison diagnoses fit and generalization on the exact V2 samples. "
            "Position and EOS metrics are teacher-forced; greedy samples are a separate generation check. "
            "This report does not access the held-out test split."
        ),
    }
    local = Path("/tmp/cogitron_96k_nano_v2_learning_diagnosis.json")
    local.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    HfApi(token=token).upload_file(
        path_or_fileobj=str(local), path_in_repo=REPORT_PATH,
        repo_id=MODEL_REPO, repo_type="model",
        commit_message="Upload CPU-only V2 train-validation learning diagnosis",
    )
    summary = {
        "train_loss": train_metrics["response_loss"],
        "train_accuracy": train_metrics["token_accuracy"],
        "validation_loss": validation_metrics["response_loss"],
        "validation_accuracy": validation_metrics["token_accuracy"],
        "first_token_accuracy_train": train_metrics["first_token_accuracy"],
        "first_token_accuracy_validation": validation_metrics["first_token_accuracy"],
        "generation_exact_matches": report["generation_exact_matches"],
        "generation_samples": len(generations),
        "uploaded": REPORT_PATH,
    }
    print("DIAGNOSIS_COMPLETE " + json.dumps(summary, separators=(",", ":")))


if __name__ == "__main__":
    main()
