"""Colab-GPU resumable supervised fine-tuning for quality-v3 lexical tasks.

Uses only the pinned CC-BY-4.0 train and validation splits. The held-out test
split is never downloaded. Checkpoints are uploaded to a separate private HF
model repository every N optimizer steps so Colab runtime interruptions are safe.
"""
from __future__ import annotations

import json
import os
import random
import tempfile
import time
from typing import Any

DATASET_ID = "teddyoas/cogitron-lexical-data"
DATASET_REVISION = "55b9f8e2cc4668cdc0459c06a1fed766276cf034"
BASE_MODEL = "teddyoas/Cogitron-TinyStories-1550"
BASE_REVISION = "6d634da39261746426d1940a771084fb7c524082"
OUTPUT_REPO = os.environ.get("OUTPUT_REPO", "teddyoas/Cogitron-Lexical-v1")
TRAIN_FILE = "versions/quality-v3/lexical_examples_cc_by_4.0/train.jsonl"
VALIDATION_FILE = "versions/quality-v3/lexical_examples_cc_by_4.0/validation.jsonl"
MAX_LENGTH = 128
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "8"))
LEARNING_RATE = float(os.environ.get("LEARNING_RATE", "2e-5"))
CHECKPOINT_EVERY = int(os.environ.get("CHECKPOINT_EVERY", "2000"))
VALIDATE_EVERY = int(os.environ.get("VALIDATE_EVERY", "500"))
MAX_STEPS = int(os.environ.get("MAX_STEPS", "1000000"))
PROGRESS_LOG_EVERY = int(os.environ.get("PROGRESS_LOG_EVERY", "10"))


def read_rows(path: str, expected_split: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    with open(path, encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            row = json.loads(line)
            if row.get("split") != expected_split:
                raise ValueError(f"Unexpected split at line {line_no}")
            if row.get("training_eligible") is not True or row.get("license") != "CC-BY-4.0":
                raise ValueError(f"Ineligible or incorrectly licensed row at line {line_no}")
            if not isinstance(row.get("prompt"), str) or not isinstance(row.get("response"), str):
                raise ValueError(f"Missing prompt/response at line {line_no}")
            if not row["prompt"].strip() or not row["response"].strip():
                raise ValueError(f"Empty prompt/response at line {line_no}")
            example_id = row.get("example_id")
            if not isinstance(example_id, str) or not example_id or example_id in seen:
                raise ValueError(f"Missing or duplicate example ID at line {line_no}")
            seen.add(example_id)
            rows.append(row)
    if not rows:
        raise ValueError(f"No eligible {expected_split} rows")
    return rows


def make_batch(tokenizer: Any, rows: list[dict[str, Any]], device: Any):
    import torch

    eos_id = tokenizer.eos_token_id
    inputs: list[list[int]] = []
    labels: list[list[int]] = []
    for row in rows:
        prompt_ids = tokenizer(
            row["prompt"], add_special_tokens=False, truncation=True,
            max_length=MAX_LENGTH // 2,
        )["input_ids"]
        response_ids = tokenizer(
            row["response"], add_special_tokens=False, truncation=True,
            max_length=MAX_LENGTH,
        )["input_ids"]
        # Add EOS as an ID, not by re-tokenizing its printable spelling.
        response_ids = response_ids[:MAX_LENGTH - len(prompt_ids)]
        response_ids.append(eos_id)
        combined = (prompt_ids + response_ids)[:MAX_LENGTH]
        if len(combined) < 2:
            continue
        x = combined[:-1]
        y = combined[1:]
        first_response_target = max(0, len(prompt_ids) - 1)
        y = [-100 if i < first_response_target else token for i, token in enumerate(y)]
        pad_count = MAX_LENGTH - 1 - len(x)
        x.extend([eos_id] * pad_count)
        y.extend([-100] * pad_count)
        inputs.append(x)
        labels.append(y)
    if not inputs:
        raise ValueError("Batch contained no usable token sequences")
    return (
        torch.tensor(inputs, dtype=torch.long, device=device),
        torch.tensor(labels, dtype=torch.long, device=device),
    )


def main() -> None:
    import torch
    from huggingface_hub import HfApi, hf_hub_download
    from tqdm.auto import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is missing. Add it to Colab Secrets; do not paste it into the notebook.")
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU detected. In Colab select Runtime > Change runtime type > T4 GPU.")

    torch.manual_seed(42)
    random.seed(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda")
    print(f"[sft] GPU: {torch.cuda.get_device_name(0)}", flush=True)

    api = HfApi(token=token)
    api.create_repo(repo_id=OUTPUT_REPO, repo_type="model", private=True, exist_ok=True)
    print("[sft] Downloading pinned train + validation only; test split is not accessed.", flush=True)
    train_path = hf_hub_download(
        DATASET_ID, TRAIN_FILE, repo_type="dataset",
        revision=DATASET_REVISION, token=token,
    )
    validation_path = hf_hub_download(
        DATASET_ID, VALIDATION_FILE, repo_type="dataset",
        revision=DATASET_REVISION, token=token,
    )
    train_rows = read_rows(train_path, "train")
    validation_rows = read_rows(validation_path, "validation")
    print(f"[sft] Verified train={len(train_rows):,}, validation={len(validation_rows):,}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL, revision=BASE_REVISION, trust_remote_code=True, token=token
    )
    if tokenizer.eos_token_id is None:
        raise RuntimeError("Base tokenizer has no EOS token.")
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, revision=BASE_REVISION, trust_remote_code=True,
        torch_dtype=torch.float32, token=token,
    ).to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")

    checkpoint_path = "training/colab_checkpoint.pt"
    step = 0
    best_validation_loss = float("inf")
    existing_files = set(api.list_repo_files(repo_id=OUTPUT_REPO, repo_type="model"))
    if checkpoint_path in existing_files:
        checkpoint = hf_hub_download(
            OUTPUT_REPO, checkpoint_path, repo_type="model", token=token
        )
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if state.get("base_revision") != BASE_REVISION or state.get("dataset_revision") != DATASET_REVISION:
            raise RuntimeError("Checkpoint provenance mismatch; refusing unsafe resume.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        step = int(state["step"])
        best_validation_loss = float(state.get("best_validation_loss", float("inf")))
        print(f"[sft] Resumed from global step {step:,}.", flush=True)
    else:
        print("[sft] Starting from the pinned base model.", flush=True)

    def upload_checkpoint(status: str) -> None:
        state = {
            "step": step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "base_model": BASE_MODEL,
            "base_revision": BASE_REVISION,
            "dataset_id": DATASET_ID,
            "dataset_revision": DATASET_REVISION,
            "best_validation_loss": best_validation_loss,
            "status": status,
        }
        with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
            torch.save(state, tmp.name)
            # HF limits repository commit creation to 128/hour. If a 429 is
            # returned, retain this local snapshot and retry rather than
            # crashing the training run and losing in-memory progress.
            for attempt in range(13):
                try:
                    api.upload_file(
                        path_or_fileobj=tmp.name,
                        path_in_repo=checkpoint_path,
                        repo_id=OUTPUT_REPO,
                        repo_type="model",
                        commit_message=f"Colab lexical SFT checkpoint step {step}",
                    )
                    break
                except Exception as exc:
                    status_code = getattr(getattr(exc, "response", None), "status_code", None)
                    if status_code != 429 or attempt == 12:
                        raise
                    wait_seconds = 300
                    print(
                        f"[sft] Hugging Face rate limit (429); keeping the checkpoint "
                        f"locally and retrying in {wait_seconds // 60} minutes "
                        f"(retry {attempt + 1}/12).",
                        flush=True,
                    )
                    time.sleep(wait_seconds)
        if not api.file_exists(repo_id=OUTPUT_REPO, filename=checkpoint_path, repo_type="model"):
            raise RuntimeError("Checkpoint upload returned but the file is not visible in the output repo.")
        print(f"[sft] Hugging Face checkpoint verified at global step {step:,}.", flush=True)

    def validate() -> float:
        model.eval()
        sample = random.Random(1000 + step).sample(
            validation_rows, min(128, len(validation_rows))
        )
        losses: list[float] = []
        with torch.inference_mode():
            for offset in range(0, len(sample), BATCH_SIZE):
                ids, targets = make_batch(tokenizer, sample[offset:offset + BATCH_SIZE], device)
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = model(input_ids=ids, labels=targets).loss
                if torch.isfinite(loss):
                    losses.append(float(loss.item()))
        model.train()
        if not losses:
            raise RuntimeError("Validation returned no finite losses.")
        return sum(losses) / len(losses)

    started = time.monotonic()
    progress = tqdm(initial=step, desc="Lexical SFT (resumable)", unit="steps")
    optimizer.zero_grad(set_to_none=True)
    try:
        while step < MAX_STEPS:
            batch_rows = random.sample(train_rows, BATCH_SIZE)
            input_ids, labels = make_batch(tokenizer, batch_rows, device)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(input_ids=input_ids, labels=labels).loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at step {step}.")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            progress.update(1)
            progress.set_postfix(loss=f"{loss.item():.4f}")
            if step % PROGRESS_LOG_EVERY == 0:
                elapsed = time.monotonic() - started
                rate = step / elapsed if elapsed > 0 else 0.0
                remaining = max(0, MAX_STEPS - step)
                eta_seconds = remaining / rate if rate > 0 else 0.0
                tqdm.write(
                    f"[progress] step={step:,}/{MAX_STEPS:,} "
                    f"({100.0 * step / MAX_STEPS:.1f}%) "
                    f"loss={loss.item():.4f} "
                    f"speed={rate:.2f} steps/s "
                    f"elapsed={elapsed / 60:.1f} min "
                    f"ETA={eta_seconds / 60:.1f} min",
                    file=None,
                )
            if step % CHECKPOINT_EVERY == 0:
                upload_checkpoint("training")
            if step % VALIDATE_EVERY == 0:
                validation_loss = validate()
                print(f"\n[sft] Validation loss step {step}: {validation_loss:.5f}", flush=True)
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
                            commit_message=f"Best validation model at step {step}",
                        )
                    print(f"[sft] Uploaded best validation model (loss={best_validation_loss:.5f}).", flush=True)
        upload_checkpoint("max_steps_reached")
    except KeyboardInterrupt:
        print("\n[sft] Interrupt received; uploading a final checkpoint.", flush=True)
        upload_checkpoint("interrupted")
    finally:
        progress.close()

    metadata = {
        "status": "checkpointed",
        "global_step": step,
        "base_model": BASE_MODEL,
        "base_revision": BASE_REVISION,
        "dataset": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "train_examples": len(train_rows),
        "validation_examples": len(validation_rows),
        "test_split_accessed": False,
        "gpu": torch.cuda.get_device_name(0),
        "best_validation_loss": best_validation_loss if best_validation_loss < float("inf") else None,
        "elapsed_seconds_this_session": round(time.monotonic() - started, 2),
        "checkpoint_path": checkpoint_path,
        "note": "Resume by rerunning this script; final held-out test evaluation is a separate stage.",
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", encoding="utf-8") as tmp:
        json.dump(metadata, tmp, indent=2)
        tmp.flush()
        api.upload_file(
            path_or_fileobj=tmp.name,
            path_in_repo="training/colab_run_metadata.json",
            repo_id=OUTPUT_REPO,
            repo_type="model",
            commit_message=f"Colab lexical SFT metadata step {step}",
        )
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
