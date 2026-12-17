"""Resumable Modal T4 supervised fine-tuning for quality-v3 lexical tasks.

The immutable quality-v3 dataset is read at its pinned revision. Training and
validation are used only for optimization/model selection; test is never read.
Each invocation is time-bounded and uploads a resumable checkpoint to a new,
separate private model repository.
"""
from __future__ import annotations

import json
import os
import tempfile
import time
from typing import Any

import modal

DATASET_ID = "teddyoas/cogitron-lexical-data"
DATASET_REVISION = "55b9f8e2cc4668cdc0459c06a1fed766276cf034"
BASE_MODEL = "teddyoas/Cogitron-TinyStories-1550"
BASE_REVISION = "6d634da39261746426d1940a771084fb7c524082"
OUTPUT_REPO = os.environ.get("OUTPUT_REPO", "teddyoas/Cogitron-Lexical-v1")
TRAIN_FILE = "versions/quality-v3/lexical_examples_cc_by_4.0/train.jsonl"
VALIDATION_FILE = "versions/quality-v3/lexical_examples_cc_by_4.0/validation.jsonl"
MAX_LENGTH = 128
BATCH_SIZE = 8
LEARNING_RATE = 2e-5
CHECKPOINT_EVERY = 200
RUN_BUDGET_SECONDS = 14 * 60

HF_TOKEN = os.environ.get("HF_TOKEN")
if not HF_TOKEN:
    raise RuntimeError("Set HF_TOKEN before running Modal.")

app = modal.App("cogitron-quality-v3-lexical-sft")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers", "huggingface_hub", "tqdm", "safetensors")
)


def _read_rows(path: str, expected_split: str) -> list[dict[str, Any]]:
    rows = []
    seen = set()
    with open(path, encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            row = json.loads(line)
            if row.get("split") != expected_split:
                raise ValueError(f"Unexpected split at line {line_no}")
            if row.get("training_eligible") is not True:
                raise ValueError(f"Ineligible row at line {line_no}")
            if row.get("license") != "CC-BY-4.0":
                raise ValueError(f"Unexpected license at line {line_no}")
            if not isinstance(row.get("prompt"), str) or not isinstance(row.get("response"), str):
                raise ValueError(f"Missing prompt/response at line {line_no}")
            if not row["prompt"].strip() or not row["response"].strip():
                raise ValueError(f"Empty prompt/response at line {line_no}")
            if row.get("example_id") in seen:
                raise ValueError(f"Duplicate example ID at line {line_no}")
            seen.add(row["example_id"])
            rows.append(row)
    if not rows:
        raise ValueError(f"No eligible {expected_split} rows")
    return rows


def _batch(tokenizer: Any, rows: list[dict[str, Any]], device: Any):
    import torch

    eos = tokenizer.eos_token_id
    inputs, labels = [], []
    for row in rows:
        prompt_ids = tokenizer(
            row["prompt"], add_special_tokens=False, truncation=True,
            max_length=MAX_LENGTH // 2,
        )["input_ids"]
        response_ids = tokenizer(
            row["response"] + (tokenizer.eos_token or ""),
            add_special_tokens=False, truncation=True,
            max_length=MAX_LENGTH,
        )["input_ids"]
        if not prompt_ids or not response_ids:
            continue
        combined = (prompt_ids + response_ids)[:MAX_LENGTH]
        if len(combined) < 2:
            continue
        x = combined[:-1]
        y = combined[1:]
        # Only score response tokens; prompt tokens provide context.
        first_response_target = max(0, len(prompt_ids) - 1)
        y = [-100 if i < first_response_target else token for i, token in enumerate(y)]
        pad = MAX_LENGTH - 1 - len(x)
        x += [eos] * pad
        y += [-100] * pad
        inputs.append(x)
        labels.append(y)
    if not inputs:
        raise ValueError("Batch contained no usable token sequences")
    return (
        torch.tensor(inputs, dtype=torch.long, device=device),
        torch.tensor(labels, dtype=torch.long, device=device),
    )


def _upload(api: Any, local_path: str, remote_path: str, message: str) -> None:
    api.upload_file(
        path_or_fileobj=local_path,
        path_in_repo=remote_path,
        repo_id=OUTPUT_REPO,
        repo_type="model",
        commit_message=message,
    )


@app.function(
    image=image,
    gpu="T4",
    timeout=20 * 60,
    secrets=[modal.Secret.from_dict({"HF_TOKEN": HF_TOKEN, "OUTPUT_REPO": OUTPUT_REPO})],
)
def train() -> dict[str, Any]:
    import random
    import torch
    from huggingface_hub import HfApi, hf_hub_download
    from tqdm.auto import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    started = time.monotonic()
    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)
    api.create_repo(repo_id=OUTPUT_REPO, repo_type="model", private=True, exist_ok=True)

    print("[sft] Downloading pinned train and validation splits; test split is not accessed.", flush=True)
    train_path = hf_hub_download(
        DATASET_ID, TRAIN_FILE, repo_type="dataset",
        revision=DATASET_REVISION, token=token,
    )
    val_path = hf_hub_download(
        DATASET_ID, VALIDATION_FILE, repo_type="dataset",
        revision=DATASET_REVISION, token=token,
    )
    train_rows = _read_rows(train_path, "train")
    val_rows = _read_rows(val_path, "validation")
    print(f"[sft] Eligible train={len(train_rows):,}; validation={len(val_rows):,}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL, revision=BASE_REVISION, trust_remote_code=True, token=token
    )
    if tokenizer.eos_token_id is None:
        raise RuntimeError("Base tokenizer has no EOS token.")
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, revision=BASE_REVISION, trust_remote_code=True,
        torch_dtype=torch.float32, token=token,
    )
    if model.config.context_length < MAX_LENGTH:
        raise RuntimeError("Base model context is shorter than the configured sequence length.")
    device = torch.device("cuda")
    model.to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")

    step = 0
    checkpoint_file = "training/checkpoint.pt"
    files = set(api.list_repo_files(repo_id=OUTPUT_REPO, repo_type="model"))
    if checkpoint_file in files:
        prior = hf_hub_download(
            OUTPUT_REPO, checkpoint_file, repo_type="model", token=token
        )
        state = torch.load(prior, map_location="cpu", weights_only=False)
        if state.get("base_revision") != BASE_REVISION or state.get("dataset_revision") != DATASET_REVISION:
            raise RuntimeError("Checkpoint provenance does not match pinned base/dataset.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        step = int(state["step"])
        print(f"[sft] Resuming from global step {step:,}.", flush=True)
    else:
        print("[sft] Starting from pinned TinyStories checkpoint.", flush=True)

    best_validation_loss = float("inf")
    validation_history: list[dict[str, float | int]] = []

    def evaluate_validation() -> float:
        model.eval()
        losses = []
        sample_rows = random.sample(val_rows, min(128, len(val_rows)))
        with torch.inference_mode():
            for offset in range(0, len(sample_rows), BATCH_SIZE):
                batch_rows = sample_rows[offset:offset + BATCH_SIZE]
                input_ids, labels = _batch(tokenizer, batch_rows, device)
                with torch.autocast("cuda", dtype=torch.float16):
                    value = model(input_ids=input_ids, labels=labels).loss
                if torch.isfinite(value):
                    losses.append(float(value.item()))
        model.train()
        if not losses:
            raise RuntimeError("Validation produced no finite losses.")
        return sum(losses) / len(losses)

    def save_checkpoint(status: str) -> None:
        state = {
            "step": step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "base_model": BASE_MODEL,
            "base_revision": BASE_REVISION,
            "dataset_id": DATASET_ID,
            "dataset_revision": DATASET_REVISION,
            "max_length": MAX_LENGTH,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "status": status,
        }
        with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
            torch.save(state, tmp.name)
            _upload(api, tmp.name, checkpoint_file, f"Lexical SFT checkpoint step {step}")
        print(f"[sft] Uploaded resumable checkpoint at step {step:,}.", flush=True)

    progress = tqdm(desc="Lexical SFT", unit="steps")
    optimizer.zero_grad(set_to_none=True)
    while time.monotonic() - started < RUN_BUDGET_SECONDS:
        chosen = random.sample(train_rows, BATCH_SIZE)
        input_ids, labels = _batch(tokenizer, chosen, device)
        with torch.autocast("cuda", dtype=torch.float16):
            output = model(input_ids=input_ids, labels=labels)
            loss = output.loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss at step {step}")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        progress.update(1)
        progress.set_postfix(loss=f"{loss.item():.4f}", global_step=step)
        if step % CHECKPOINT_EVERY == 0:
            save_checkpoint("training")
        if step % 500 == 0:
            validation_loss = evaluate_validation()
            validation_history.append({"step": step, "loss": validation_loss})
            print(f"[sft] Validation loss at step {step}: {validation_loss:.5f}", flush=True)
            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                with tempfile.TemporaryDirectory() as best_dir:
                    model.save_pretrained(best_dir, safe_serialization=True)
                    tokenizer.save_pretrained(best_dir)
                    api.upload_folder(
                        folder_path=best_dir,
                        repo_id=OUTPUT_REPO,
                        repo_type="model",
                        path_in_repo="best",
                        commit_message=f"Save best lexical SFT model at step {step}",
                    )
    progress.close()
    save_checkpoint("resumable")

    # Export inference-ready weights separately from the optimizer checkpoint.
    model.eval()
    with tempfile.TemporaryDirectory() as tmpdir:
        model.save_pretrained(tmpdir, safe_serialization=True)
        tokenizer.save_pretrained(tmpdir)
        api.upload_folder(
            folder_path=tmpdir,
            repo_id=OUTPUT_REPO,
            repo_type="model",
            path_in_repo="model",
            commit_message=f"Upload lexical SFT model export at step {step}",
        )

    metadata = {
        "status": "partial",
        "global_step": step,
        "new_steps_this_run": progress.n,
        "base_model": BASE_MODEL,
        "base_revision": BASE_REVISION,
        "dataset": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "train_examples": len(train_rows),
        "validation_examples": len(val_rows),
        "test_split_accessed": False,
        "validation_history": validation_history,
        "best_validation_loss": best_validation_loss if validation_history else None,
        "gpu": "T4",
        "max_length": MAX_LENGTH,
        "note": "This stage trains and checkpoints; held-out evaluation/promotion is a separate stage.",
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", encoding="utf-8") as tmp:
        json.dump(metadata, tmp, indent=2)
        tmp.flush()
        _upload(api, tmp.name, "training/run_metadata.json", "Update lexical SFT run metadata")
    return metadata


@app.local_entrypoint()
def main() -> None:
    result = train.remote()
    print(json.dumps(result, indent=2))
