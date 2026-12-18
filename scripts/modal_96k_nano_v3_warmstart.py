"""Modal T4 run: Cogitron 96K Nano V3 warm-started from the V2 best checkpoint.

Uses pinned train/validation files only, uniform reservoir samples, and a protected
test split. Checkpoints are persisted to a Modal Volume and periodically uploaded
to the Hugging Face model repository.
"""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import modal

APP_NAME = "cogitron-96k-nano-v3-warmstart"
VOLUME_NAME = "cogitron-seq2seq-checkpoints"
MODEL_REPO = "teddyoas/Cogitron-Lexical-v1"
DATASET_REPO = "teddyoas/cogitron-lexical-data"
DATASET_REVISION = "55b9f8e2cc4668cdc0459c06a1fed766276cf034"
DATASET_DIR = "versions/quality-v3/lexical_examples_cc_by_4.0"
TOKENIZER_PATH = "tokenizers/cogitron-bpe-96k"
V2_CHECKPOINT = "experiments/96k-nano-generalization-v2/model_weights.pt"
ARTIFACT_DIR = "experiments/96k-nano-generalization-v3-modal-t4"

TRAIN_SIZE = 32_000
VALIDATION_SIZE = 1_000
TRAIN_SEED = 20261224
VALIDATION_SEED = 20261225
MAX_STEPS = 12_000
BATCH_SIZE = 4
EVAL_BATCH_SIZE = 4
LEARNING_RATE = 5e-5
WARMUP_STEPS = 300
EVAL_EVERY = 500
SAVE_EVERY = 500
LOG_EVERY = 50
UPLOAD_EVERY = 1_000

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch>=2.5", "numpy>=1.24", "tokenizers==0.22.1", "transformers==4.57.1", "huggingface_hub==0.36.0", "datasets>=2.16")
    .env({"PYTHONPATH": "/root/src", "PYTHONUNBUFFERED": "1"})
    .add_local_dir("src", remote_path="/root/src", copy=True)
)


def reservoir_jsonl(path: str, count: int, seed: int, expected_split: str):
    rng = random.Random(seed)
    selected = []
    seen = 0
    with open(path, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            row = json.loads(line)
            if row.get("split") != expected_split:
                raise ValueError(f"Split mismatch in {expected_split} file at line {line_no}")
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
        raise RuntimeError(f"Expected {count} {expected_split} rows; found {len(selected)}")
    return selected, seen


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def normalize(text: str) -> str:
    return " ".join(text.casefold().split())


@app.function(
    image=image,
    gpu="T4",
    timeout=86_400,
    cpu=8,
    memory=16_384,
    volumes={"/checkpoints": volume},
    secrets=[modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})],
)
def run_experiment() -> dict:
    print("[V3 STARTUP] Remote function entered; preparing imports.", flush=True)
    import torch
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from cogitron.data.tokenizer import CogitronTokenizer
    from cogitron.model.seq2seq import CogitronSeq2Seq
    from cogitron.train.seq2seq_supervised import train_supervised

    print("[V3 STARTUP] Imports completed; checking credentials and CUDA.", flush=True)
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is missing from the Modal function environment.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; refusing to run this GPU experiment.")
    torch.manual_seed(TRAIN_SEED)
    torch.cuda.manual_seed_all(TRAIN_SEED)

    print(f"[V3 STARTUP] CUDA ready: {torch.cuda.get_device_name(0)}; initializing workspace.", flush=True)
    started = time.monotonic()
    work = Path("/tmp/cogitron-v3-data")
    work.mkdir(parents=True, exist_ok=True)
    output = Path("/checkpoints/seq2seq_96k_nano_v3_warmstart")
    output.mkdir(parents=True, exist_ok=True)
    for stale in ("metrics.jsonl", "latest.pt", "best.pt"):
        candidate = output / stale
        if candidate.exists():
            candidate.unlink()

    api = HfApi(token=token)
    print("[V3] Downloading pinned tokenizer and V2 best checkpoint.", flush=True)
    tokenizer_root = Path(snapshot_download(
        repo_id=MODEL_REPO, repo_type="model",
        allow_patterns=[f"{TOKENIZER_PATH}/*"], token=token,
    ))
    tokenizer_dir = tokenizer_root / TOKENIZER_PATH
    tokenizer = CogitronTokenizer.load(tokenizer_dir)
    if (tokenizer.vocab_size, int(tokenizer.eos_token_id), int(tokenizer.pad_token_id)) != (96001, 0, 96000):
        raise RuntimeError("96K tokenizer contract mismatch; refusing to train.")

    v2_path = hf_hub_download(
        repo_id=MODEL_REPO, repo_type="model", filename=V2_CHECKPOINT, token=token,
    )
    v2 = torch.load(v2_path, map_location="cpu", weights_only=False)
    if int(v2.get("pad_token_id", -1)) != 96000 or int(v2.get("eos_token_id", -1)) != 0:
        raise RuntimeError("V2 checkpoint PAD/EOS IDs do not match the 96K tokenizer.")
    model_cfg = dict(v2["model_cfg"])
    model_cfg["pad_token_id"] = 96000
    del v2

    print("[V3] Downloading train and validation only; test split is not accessed.", flush=True)
    train_source = hf_hub_download(
        repo_id=DATASET_REPO, repo_type="dataset",
        filename=f"{DATASET_DIR}/train.jsonl", revision=DATASET_REVISION, token=token,
    )
    val_source = hf_hub_download(
        repo_id=DATASET_REPO, repo_type="dataset",
        filename=f"{DATASET_DIR}/validation.jsonl", revision=DATASET_REVISION, token=token,
    )
    train_rows, train_seen = reservoir_jsonl(train_source, TRAIN_SIZE, TRAIN_SEED, "train")
    val_rows, val_seen = reservoir_jsonl(val_source, VALIDATION_SIZE, VALIDATION_SEED, "validation")
    train_path, val_path = work / "train.jsonl", work / "validation.jsonl"
    write_jsonl(train_path, train_rows)
    write_jsonl(val_path, val_rows)

    cfg = {
        "model": model_cfg,
        "data": {
            "tokenizer_path": str(tokenizer_dir),
            "train_path": str(train_path),
            "val_path": str(val_path),
            "pad_token": "<|pad|>",
            "decoder_start_token_id": 96000,
            "num_workers": 4,
        },
        "train": {
            "output_dir": str(output),
            "initial_checkpoint": v2_path,
            "batch_size": BATCH_SIZE,
            "eval_batch_size": EVAL_BATCH_SIZE,
            "grad_accum_steps": 1,
            "learning_rate": LEARNING_RATE,
            "weight_decay": 0.01,
            "betas": [0.9, 0.95],
            "max_steps": MAX_STEPS,
            "warmup_steps": WARMUP_STEPS,
            "scheduler": "cosine",
            "eval_every": EVAL_EVERY,
            "save_every": SAVE_EVERY,
            "log_every": LOG_EVERY,
            "max_grad_norm": 1.0,
            "moe_aux_loss_coef": 0.01,
            "seed": TRAIN_SEED,
            "device": "cuda",
            "dtype": "float16",
        },
    }
    provenance = {
        "base_checkpoint": f"{MODEL_REPO}/{V2_CHECKPOINT}",
        "dataset_repo": DATASET_REPO,
        "dataset_revision": DATASET_REVISION,
        "train_sample_size": TRAIN_SIZE,
        "train_eligible_rows_scanned": train_seen,
        "validation_sample_size": VALIDATION_SIZE,
        "validation_eligible_rows_scanned": val_seen,
        "train_seed": TRAIN_SEED,
        "validation_seed": VALIDATION_SEED,
        "test_split_accessed": False,
        "device": torch.cuda.get_device_name(0),
        "gpu": "T4",
    }
    (output / "experiment_config.json").write_text(
        json.dumps({"config": cfg, "provenance": provenance}, indent=2),
        encoding="utf-8",
    )
    api.upload_file(
        path_or_fileobj=str(output / "experiment_config.json"),
        path_in_repo=f"{ARTIFACT_DIR}/experiment_config.json",
        repo_id=MODEL_REPO, repo_type="model",
        commit_message="Record Cogitron V3 Modal T4 experiment configuration",
    )
    print(
        f"=== COGITRON V3 MODAL T4 === GPU={torch.cuda.get_device_name(0)} "
        f"TRAIN={TRAIN_SIZE} VALIDATION={VALIDATION_SIZE} STEPS={MAX_STEPS} "
        "WARM_START=V2 TEST_SPLIT=PROTECTED",
        flush=True,
    )

    last_upload_step = 0

    def upload_checkpoints(step: int, final: bool = False) -> None:
        nonlocal last_upload_step
        volume.commit()
        names = ["metrics.jsonl", "latest.pt", "best.pt"] if final else ["metrics.jsonl", "latest.pt", "best.pt"]
        for name in names:
            local = output / name
            if local.is_file():
                api.upload_file(
                    path_or_fileobj=str(local),
                    path_in_repo=f"{ARTIFACT_DIR}/{name}",
                    repo_id=MODEL_REPO, repo_type="model",
                    commit_message=f"Cogitron V3 Modal T4 checkpoint at step {step}",
                )
        last_upload_step = step
        print(f"[V3] Persisted and uploaded checkpoint artifacts at step {step}.", flush=True)

    def log(message: str) -> None:
        print(message, flush=True)
        if not message.startswith("microbatch="):
            return
        try:
            step = int(message.split("microbatch=", 1)[1].split()[0])
        except (ValueError, IndexError):
            return
        if step >= UPLOAD_EVERY and step % UPLOAD_EVERY == 0 and step > last_upload_step:
            upload_checkpoints(step)

    training = train_supervised(cfg, log=log)
    best_path = output / "best.pt"
    if not best_path.is_file():
        raise RuntimeError("Training completed without a best validation checkpoint.")
    best = torch.load(best_path, map_location="cpu", weights_only=False)
    model = CogitronSeq2Seq(best["model_cfg"]).cuda().eval()
    model.load_state_dict(best["model_state"], strict=True)

    generations = []
    for row in val_rows[:64]:
        source_ids = tokenizer.encode(row["prompt"])[:model.max_source_length]
        source = torch.tensor([source_ids], dtype=torch.long, device="cuda")
        source_mask = torch.ones_like(source, dtype=torch.bool)
        generated = [int(best["decoder_start_token_id"])]
        termination = "max_length"
        with torch.inference_mode():
            memory, _ = model.encode(source, source_mask)
            for _ in range(model.max_target_length):
                decoder = torch.tensor([generated], dtype=torch.long, device="cuda")
                decoder_mask = torch.ones_like(decoder, dtype=torch.bool)
                logits, _ = model.decode(decoder, memory, source_mask, decoder_mask)
                next_id = int(logits[0, -1].argmax().item())
                if next_id == int(tokenizer.eos_token_id):
                    termination = "eos"
                    break
                if next_id == int(tokenizer.pad_token_id):
                    termination = "pad"
                    break
                generated.append(next_id)
        answer = tokenizer.decode(generated[1:]).strip()
        generations.append({
            "prompt": row["prompt"],
            "reference": row["response"],
            "generated": answer,
            "generated_tokens": len(generated) - 1,
            "termination_reason": termination,
            "exact_match_normalized": normalize(answer) == normalize(row["response"]),
        })

    metrics_path = output / "metrics.jsonl"
    history = [
        json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ] if metrics_path.exists() else []
    report = {
        "experiment": "Cogitron 96K Nano V3 warm-start fine-tuning on Modal T4",
        "status": "training_completed",
        "gpu": torch.cuda.get_device_name(0),
        "base_checkpoint": f"{MODEL_REPO}/{V2_CHECKPOINT}",
        "dataset_repo": DATASET_REPO,
        "dataset_revision": DATASET_REVISION,
        "train_sample_size": len(train_rows),
        "train_eligible_rows_scanned": train_seen,
        "validation_sample_size": len(val_rows),
        "validation_eligible_rows_scanned": val_seen,
        "train_seed": TRAIN_SEED,
        "validation_seed": VALIDATION_SEED,
        "test_split_accessed": False,
        "training": training,
        "best_checkpoint_step": int(best["step"]),
        "best_validation_metrics": best["metrics"],
        "validation_history": history,
        "generation_sample_count": len(generations),
        "generation_exact_matches": sum(x["exact_match_normalized"] for x in generations),
        "generation_unique_answers": len({normalize(x["generated"]) for x in generations}),
        "generation_termination_counts": {
            key: sum(x["termination_reason"] == key for x in generations)
            for key in sorted({x["termination_reason"] for x in generations})
        },
        "generations": generations,
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    (output / "training_summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    best_model = {
        "model_cfg": best["model_cfg"],
        "model_state": best["model_state"],
        "pad_token_id": best["pad_token_id"],
        "eos_token_id": best["eos_token_id"],
        "decoder_start_token_id": best["decoder_start_token_id"],
        "step": best["step"],
        "metrics": best["metrics"],
    }
    torch.save(best_model, output / "model_weights.pt")
    volume.commit()
    for name in ("best.pt", "latest.pt", "metrics.jsonl", "training_summary.json",
                 "experiment_config.json", "model_weights.pt"):
        local = output / name
        if local.is_file():
            api.upload_file(
                path_or_fileobj=str(local),
                path_in_repo=f"{ARTIFACT_DIR}/{name}",
                repo_id=MODEL_REPO, repo_type="model",
                commit_message="Publish Cogitron V3 Modal T4 training artifacts",
            )
    print("=== COGITRON V3 MODAL T4 TRAINING AND HF UPLOAD COMPLETED ===", flush=True)
    return report


@app.local_entrypoint()
def main() -> None:
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("Set HF_TOKEN in the local environment before running Modal.")
    print("[V3 LOCAL] Submitting remote T4 function.", flush=True)
    try:
        report = run_experiment.remote()
    except Exception as exc:
        import traceback
        print(f"[V3 LOCAL FATAL] Remote execution failed: {type(exc).__name__}: {exc}", flush=True)
        traceback.print_exc()
        raise
    print("[V3 LOCAL] Remote function returned; final report follows.", flush=True)
    print(json.dumps({
        "status": report["status"],
        "gpu": report["gpu"],
        "best_checkpoint_step": report["best_checkpoint_step"],
        "best_validation_metrics": report["best_validation_metrics"],
        "generation_exact_matches": report["generation_exact_matches"],
        "generation_sample_count": report["generation_sample_count"],
        "test_split_accessed": report["test_split_accessed"],
    }, indent=2))
