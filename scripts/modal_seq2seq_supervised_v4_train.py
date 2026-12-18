"""Supervised prompt-to-response v4 training on a Modal T4 (1,000 optimizer updates).

Run after setting HF_TOKEN in the local environment:
    modal run scripts/modal_seq2seq_supervised_v4_train.py
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import modal

APP_NAME = "cogitron-seq2seq-supervised-v4"
VOLUME_NAME = "cogitron-seq2seq-checkpoints"
DATASET_REPO = "teddyoas/cogitron-lexical-data"
DATASET_REVISION = "55b9f8e2cc4668cdc0459c06a1fed766276cf034"
DATASET_DIR = "versions/quality-v3/lexical_examples_cc_by_4.0"


def _write_random_eligible_subset(source_path: str, destination_path: Path, limit: int, seed: int) -> int:
    """Reservoir-sample eligible prompt/response pairs across the entire split."""
    import random

    rng = random.Random(seed)
    reservoir = []
    seen = 0
    with open(source_path, encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if not row.get("training_eligible", False):
                continue
            prompt = str(row.get("prompt", "")).strip()
            response = str(row.get("response", "")).strip()
            if not prompt or not response:
                continue
            seen += 1
            item = {"prompt": prompt, "response": response, "training_eligible": True}
            if len(reservoir) < limit:
                reservoir.append(item)
            else:
                index = rng.randrange(seen)
                if index < limit:
                    reservoir[index] = item
    if not reservoir:
        raise RuntimeError(f"No eligible examples found in {source_path}")
    with destination_path.open("w", encoding="utf-8") as destination:
        for row in reservoir:
            destination.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(reservoir)


app = modal.App(APP_NAME)
checkpoints = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch>=2.5", "numpy>=1.24", "datasets>=2.16", "tokenizers>=0.15",
        "transformers>=4.38", "huggingface_hub>=0.25")
    .env({"PYTHONPATH": "/root/src"})
    .add_local_dir("src", remote_path="/root/src", copy=True))


@app.function(image=image, gpu="T4", timeout=1800, cpu=2, memory=8192,
    volumes={"/checkpoints": checkpoints},
    secrets=[modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})])
def train_trial() -> dict:
    import torch
    from huggingface_hub import hf_hub_download

    from cogitron.data.tokenizer import CogitronTokenizer
    from cogitron.train.seq2seq_supervised import train_supervised

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN missing")
    if not torch.cuda.is_available():
        raise RuntimeError("Modal T4 CUDA is unavailable")
    work = Path("/tmp/cogitron-supervised")
    work.mkdir(parents=True, exist_ok=True)
    data_dir = work / "data"
    data_dir.mkdir(exist_ok=True)
    counts = {}
    seed = 20261219
    for split, limit, split_seed in (("train", 8000, seed), ("validation", 1000, seed + 1)):
        source = hf_hub_download(repo_id=DATASET_REPO, repo_type="dataset",
            filename=f"{DATASET_DIR}/{split}.jsonl", revision=DATASET_REVISION, token=token)
        count = _write_random_eligible_subset(
            source, data_dir / f"{split}.jsonl", limit, split_seed
        )
        counts[split] = count

    tokenizer_dir = work / "tokenizer"
    tokenizer = CogitronTokenizer.from_config({"backend": "hf", "hf_name": "gpt2"})
    tokenizer.ensure_pad_token("<|pad|>")
    tokenizer.save(tokenizer_dir)
    output_dir = Path("/checkpoints/seq2seq_supervised_v4")
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model": {"emb_dim": 128, "n_heads": 4, "n_kv_heads": 4,
            "encoder_layers": 2, "decoder_layers": 2, "ffn_dim": 342,
            "max_source_length": 128, "max_target_length": 96, "drop_rate": 0.05,
            "use_rope": True, "tie_embeddings": True, "scale_tied_embeddings": True,
            "moe_experts": 0, "router_z_loss_coef": 0.001},
        "data": {"tokenizer_path": str(tokenizer_dir),
            "train_path": str(data_dir / "train.jsonl"),
            "val_path": str(data_dir / "validation.jsonl"),
            "pad_token": "<|pad|>", "num_workers": 0},
        "train": {"output_dir": str(output_dir), "batch_size": 8, "eval_batch_size": 16,
            "grad_accum_steps": 2, "learning_rate": 0.0003, "weight_decay": 0.1,
            "betas": [0.9, 0.95], "max_steps": 2000, "eval_every": 200,
            "save_every": 200, "log_every": 50, "max_grad_norm": 1.0,
            "moe_aux_loss_coef": 0.01, "seed": 20261219, "device": "cuda",
            "dtype": "float16"},
    }
    started = time.monotonic()
    last_commit = started
    def log(message):
        nonlocal last_commit
        print(message, flush=True)
        if time.monotonic() - last_commit > 120:
            checkpoints.commit()
            last_commit = time.monotonic()
    log(f"GPU={torch.cuda.get_device_name(0)} | examples={counts}")
    result = train_supervised(cfg, log=log)
    summary = {"result": result, "gpu": torch.cuda.get_device_name(0),
        "examples": counts, "optimizer_updates": result["steps"] // 2,
        "checkpoint_dir": str(output_dir), "elapsed_seconds": round(time.monotonic() - started, 1)}
    (output_dir / "trial_summary.json").write_text(json.dumps(summary, indent=2))
    checkpoints.commit()
    return summary


@app.local_entrypoint()
def main():
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("Set HF_TOKEN from Colab Secrets before running")
    print(json.dumps(train_trial.remote(), indent=2))
