"""CPU-only Colab V3 fine-tuning of 96K Nano from the verified V2 checkpoint.

Uses a 32k uniform reservoir sample of the pinned train split and an independent
1k validation sample. The test split is never downloaded. Checkpoints and reports
are uploaded periodically to the model repository.
"""
from __future__ import annotations

import json
import os
import random
import tempfile
import time
from pathlib import Path

import torch

MODEL_REPO = "teddyoas/Cogitron-Lexical-v1"
DATASET_REPO = "teddyoas/cogitron-lexical-data"
DATASET_REVISION = "55b9f8e2cc4668cdc0459c06a1fed766276cf034"
DATASET_DIR = "versions/quality-v3/lexical_examples_cc_by_4.0"
TOKENIZER_PATH = "tokenizers/cogitron-bpe-96k"
V2_CHECKPOINT = "experiments/96k-nano-generalization-v2/model_weights.pt"
OUTPUT_DIR = Path("/content/cogitron-v3-output")
ARTIFACT_DIR = "experiments/96k-nano-generalization-v3-cpu"

TRAIN_SIZE = 32_000
VALIDATION_SIZE = 1_000
TRAIN_SEED = 20261224
VALIDATION_SEED = 20261225
MAX_MICROBATCHES = 12_000
BATCH_SIZE = 4
EVAL_BATCH_SIZE = 8
LEARNING_RATE = 5e-5
WARMUP_STEPS = 300
EVAL_EVERY = 500
SAVE_EVERY = 500
LOG_EVERY = 50


def reservoir_jsonl(path: str, count: int, seed: int, split: str) -> tuple[list[dict], int]:
    rng = random.Random(seed)
    selected: list[dict] = []
    seen = 0
    with open(path, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            row = json.loads(line)
            if row.get("split") != split:
                raise ValueError(f"Split mismatch in {split} file at line {line_no}")
            if row.get("training_eligible") is not True:
                continue
            prompt = str(row.get("prompt", "")).strip()
            response = str(row.get("response", "")).strip()
            if not prompt or not response:
                continue
            seen += 1
            item = {"prompt": prompt, "response": response, "training_eligible": True}
            if len(selected) < count:
                selected.append(item)
            else:
                j = rng.randrange(seen)
                if j < count:
                    selected[j] = item
    if len(selected) != count:
        raise RuntimeError(f"Expected {count} {split} rows, found {len(selected)}")
    return selected, seen


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows),
                    encoding="utf-8")


def main() -> None:
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from huggingface_hub.utils import disable_progress_bars
    from cogitron.data.tokenizer import CogitronTokenizer
    from cogitron.train.seq2seq_supervised import train_supervised

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN must be loaded from Colab Secrets.")
    if torch.cuda.is_available():
        raise RuntimeError("This experiment is CPU-only. Select a CPU runtime; no GPU will be used.")
    disable_progress_bars()
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    torch.manual_seed(TRAIN_SEED)

    api = HfApi(token=token)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    work = Path("/content/cogitron-v3-data")
    work.mkdir(parents=True, exist_ok=True)

    print("[V3] Downloading only pinned train and validation files.", flush=True)
    train_source = hf_hub_download(
        repo_id=DATASET_REPO, repo_type="dataset",
        filename=f"{DATASET_DIR}/train.jsonl", revision=DATASET_REVISION, token=token)
    validation_source = hf_hub_download(
        repo_id=DATASET_REPO, repo_type="dataset",
        filename=f"{DATASET_DIR}/validation.jsonl", revision=DATASET_REVISION, token=token)
    train_rows, train_seen = reservoir_jsonl(train_source, TRAIN_SIZE, TRAIN_SEED, "train")
    validation_rows, validation_seen = reservoir_jsonl(
        validation_source, VALIDATION_SIZE, VALIDATION_SEED, "validation")
    train_path, validation_path = work / "train.jsonl", work / "validation.jsonl"
    write_jsonl(train_path, train_rows)
    write_jsonl(validation_path, validation_rows)

    print("[V3] Downloading verified 96K tokenizer and V2 starting checkpoint.", flush=True)
    tokenizer_root = Path(snapshot_download(
        repo_id=MODEL_REPO, repo_type="model",
        allow_patterns=[f"{TOKENIZER_PATH}/*"], token=token))
    tokenizer_dir = tokenizer_root / TOKENIZER_PATH
    tokenizer = CogitronTokenizer.load(tokenizer_dir)
    if (tokenizer.vocab_size, int(tokenizer.eos_token_id), int(tokenizer.pad_token_id)) != (96001, 0, 96000):
        raise RuntimeError("Tokenizer contract mismatch; refusing to train.")
    v2_path = hf_hub_download(repo_id=MODEL_REPO, repo_type="model",
                              filename=V2_CHECKPOINT, token=token)
    v2 = torch.load(v2_path, map_location="cpu", weights_only=False)
    if int(v2.get("pad_token_id", -1)) != 96000 or int(v2.get("eos_token_id", -1)) != 0:
        raise RuntimeError("V2 checkpoint special-token IDs do not match the 96K tokenizer.")
    model_cfg = dict(v2["model_cfg"])
    model_cfg["pad_token_id"] = 96000
    del v2

    cfg = {
        "model": model_cfg,
        "data": {
            "tokenizer_path": str(tokenizer_dir),
            "train_path": str(train_path),
            "val_path": str(validation_path),
            "pad_token": "<|pad|>",
            "decoder_start_token_id": 96000,
            "num_workers": 0,
        },
        "train": {
            "output_dir": str(OUTPUT_DIR),
            "initial_checkpoint": v2_path,
            "batch_size": BATCH_SIZE,
            "eval_batch_size": EVAL_BATCH_SIZE,
            "grad_accum_steps": 1,
            "learning_rate": LEARNING_RATE,
            "weight_decay": 0.01,
            "betas": [0.9, 0.95],
            "max_steps": MAX_MICROBATCHES,
            "warmup_steps": WARMUP_STEPS,
            "scheduler": "cosine",
            "eval_every": EVAL_EVERY,
            "save_every": SAVE_EVERY,
            "log_every": LOG_EVERY,
            "max_grad_norm": 1.0,
            "moe_aux_loss_coef": 0.01,
            "seed": TRAIN_SEED,
            "device": "cpu",
            "dtype": "float32",
        },
    }
    (OUTPUT_DIR / "experiment_config.json").write_text(json.dumps({
        **cfg,
        "provenance": {
            "base_checkpoint": f"{MODEL_REPO}/{V2_CHECKPOINT}",
            "dataset_repo": DATASET_REPO,
            "dataset_revision": DATASET_REVISION,
            "train_sample_size": TRAIN_SIZE,
            "train_eligible_rows_scanned": train_seen,
            "validation_sample_size": VALIDATION_SIZE,
            "validation_eligible_rows_scanned": validation_seen,
            "train_seed": TRAIN_SEED,
            "validation_seed": VALIDATION_SEED,
            "test_split_accessed": False,
            "device": "CPU",
        },
    }, indent=2))

    print("=== COGITRON V3 CONFIGURATION VERIFIED ===", flush=True)
    print(f"TRAIN_ROWS={TRAIN_SIZE:,} | VALIDATION_ROWS={VALIDATION_SIZE:,}", flush=True)
    print(f"MICROBATCHES={MAX_MICROBATCHES:,} | BATCH_SIZE={BATCH_SIZE}", flush=True)
    print(f"ESTIMATED_TRAIN_EXAMPLE_EXPOSURES={MAX_MICROBATCHES * BATCH_SIZE:,}", flush=True)
    print(f"DEVICE=CPU | TEST_SPLIT=PROTECTED | TRAINING=READY", flush=True)

    # Publish an immutable provenance/config record before training starts.
    api.upload_file(path_or_fileobj=str(OUTPUT_DIR / "experiment_config.json"),
                    path_in_repo=f"{ARTIFACT_DIR}/experiment_config.json",
                    repo_id=MODEL_REPO, repo_type="model",
                    commit_message="Add Cogitron V3 CPU fine-tuning configuration")

    started = time.monotonic()
    last_uploaded_step = 0

    def log(message: str) -> None:
        nonlocal last_uploaded_step
        print(message, flush=True)
        # Training logs precede the checkpoint write at a step; upload only
        # checkpoints from an earlier completed save interval.
        if "microbatch=" not in message:
            return
        try:
            step = int(message.split("microbatch=", 1)[1].split()[0])
        except (ValueError, IndexError):
            return
        if step >= SAVE_EVERY and step // SAVE_EVERY > last_uploaded_step // SAVE_EVERY:
            for local_name in ("latest.pt", "best.pt", "metrics.jsonl"):
                local_path = OUTPUT_DIR / local_name
                if local_path.is_file():
                    api.upload_file(path_or_fileobj=str(local_path),
                        path_in_repo=f"{ARTIFACT_DIR}/{local_name}",
                        repo_id=MODEL_REPO, repo_type="model",
                        commit_message=f"Cogitron V3 CPU checkpoint update near step {step}")
            last_uploaded_step = step

    result = train_supervised(cfg, log=log)
    best_path = OUTPUT_DIR / "best.pt"
    if not best_path.is_file():
        raise RuntimeError("Training ended without a best validation checkpoint.")
    best = torch.load(best_path, map_location="cpu", weights_only=False)
    model_only = {
        "model_cfg": best["model_cfg"], "model_state": best["model_state"],
        "pad_token_id": best["pad_token_id"], "eos_token_id": best["eos_token_id"],
        "decoder_start_token_id": best["decoder_start_token_id"],
        "step": best["step"], "metrics": best["metrics"],
    }
    model_path = OUTPUT_DIR / "model_weights.pt"
    torch.save(model_only, model_path)
    summary = {
        "experiment": "Cogitron 96K Nano V3 CPU fine-tuning",
        "status": "training_completed",
        "device": "CPU", "gpu_compute_used": False,
        "base_checkpoint": f"{MODEL_REPO}/{V2_CHECKPOINT}",
        "dataset_repo": DATASET_REPO, "dataset_revision": DATASET_REVISION,
        "train_sample_size": TRAIN_SIZE, "train_eligible_rows_scanned": train_seen,
        "validation_sample_size": VALIDATION_SIZE,
        "validation_eligible_rows_scanned": validation_seen,
        "train_sampling_seed": TRAIN_SEED, "validation_sampling_seed": VALIDATION_SEED,
        "test_split_accessed": False,
        "training": result,
        "best_checkpoint_step": int(best["step"]),
        "best_validation_metrics": best["metrics"],
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "note": "Validation selected checkpoint; test split was not used for tuning.",
    }
    summary_path = OUTPUT_DIR / "training_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    for local_name in ("model_weights.pt", "training_summary.json", "metrics.jsonl", "experiment_config.json"):
        local_path = OUTPUT_DIR / local_name
        if local_path.is_file():
            api.upload_file(path_or_fileobj=str(local_path),
                path_in_repo=f"{ARTIFACT_DIR}/{local_name}",
                repo_id=MODEL_REPO, repo_type="model",
                commit_message="Publish Cogitron V3 CPU fine-tuning artifacts")
    print("=== COGITRON V3 TRAINING AND HF UPLOAD COMPLETED ===", flush=True)
    print(json.dumps({
        "best_checkpoint_step": summary["best_checkpoint_step"],
        "best_validation_loss": best["metrics"]["response_loss"],
        "best_validation_accuracy": best["metrics"]["token_accuracy"],
        "uploaded": f"{ARTIFACT_DIR}/",
        "test_split_accessed": False,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
