"""Small, resumable Modal GPU trial for Cogitron encoder-decoder pretraining.

Run from the repository root:
    modal run scripts/modal_seq2seq_train.py

HF_TOKEN must be present in the local environment. It is transferred to a
Modal Secret at invocation time and is never written to source or checkpoints.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import modal

APP_NAME = "cogitron-seq2seq-generation-quality-v1"
VOLUME_NAME = "cogitron-seq2seq-checkpoints"
DATASET_REPO = "teddyoas/cogitron-lexical-data"
DATASET_REVISION = "55b9f8e2cc4668cdc0459c06a1fed766276cf034"
DATASET_DIR = "versions/quality-v3/lexical_examples_cc_by_4.0"

app = modal.App(APP_NAME)
checkpoints = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.5",
        "numpy>=1.24",
        "pyyaml>=6",
        "tqdm>=4.66",
        "datasets>=2.16",
        "tokenizers>=0.15",
        "transformers>=4.38",
        "accelerate>=0.27",
        "safetensors>=0.4",
        "huggingface_hub>=0.25",
    )
    .env({"PYTHONPATH": "/root/src"})
    .add_local_dir("src", remote_path="/root/src", copy=True)
)


@app.function(
    image=image,
    gpu="T4",
    timeout=1800,
    cpu=2,
    memory=8192,
    volumes={"/checkpoints": checkpoints},
    secrets=[modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})],
)
def train_trial() -> dict:
    import torch
    from huggingface_hub import hf_hub_download

    from cogitron.data.tokenizer import CogitronTokenizer
    from cogitron.train.seq2seq_pretrain import pretrain_seq2seq

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN was not provided to the Modal function")
    if not torch.cuda.is_available():
        raise RuntimeError("Modal function did not receive a CUDA GPU")

    work = Path("/tmp/cogitron-trial")
    work.mkdir(parents=True, exist_ok=True)
    data_dir = work / "data"
    data_dir.mkdir(exist_ok=True)

    train_source = hf_hub_download(
        repo_id=DATASET_REPO,
        repo_type="dataset",
        filename=f"{DATASET_DIR}/train.jsonl",
        revision=DATASET_REVISION,
        token=token,
    )
    val_source = hf_hub_download(
        repo_id=DATASET_REPO,
        repo_type="dataset",
        filename=f"{DATASET_DIR}/validation.jsonl",
        revision=DATASET_REVISION,
        token=token,
    )

    def prepare_split(source: str, destination: Path, limit: int) -> int:
        count = 0
        with open(source, encoding="utf-8") as src, destination.open("w", encoding="utf-8") as dst:
            for line in src:
                row = json.loads(line)
                if not row.get("training_eligible", False):
                    continue
                prompt = str(row.get("prompt", "")).strip()
                response = str(row.get("response", "")).strip()
                if not prompt or not response:
                    continue
                dst.write(json.dumps({"text": f"{prompt}\n{response}"}, ensure_ascii=False) + "\n")
                count += 1
                if count >= limit:
                    break
        if count == 0:
            raise RuntimeError(f"No training-eligible examples found in {source}")
        return count

    train_count = prepare_split(train_source, data_dir / "train.jsonl", 8000)
    val_count = prepare_split(val_source, data_dir / "validation.jsonl", 1000)

    tokenizer_dir = work / "tokenizer"
    tokenizer = CogitronTokenizer.from_config({"backend": "hf", "hf_name": "gpt2"})
    tokenizer.save(tokenizer_dir)

    output_dir = Path("/checkpoints/seq2seq_generation_quality_v1")
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model": {
            "emb_dim": 128,
            "n_heads": 4,
            "n_kv_heads": 4,
            "encoder_layers": 2,
            "decoder_layers": 2,
            "ffn_dim": 342,
            "max_source_length": 128,
            "max_target_length": 64,
            "drop_rate": 0.05,
            "use_rope": True,
            "tie_embeddings": True,
            "scale_tied_embeddings": True,
            "moe_experts": 0,
            "router_z_loss_coef": 0.001,
        },
        "data": {
            "processed_dir": str(data_dir),
            "train_path": str(data_dir / "train.jsonl"),
            "val_path": str(data_dir / "validation.jsonl"),
            "tokenizer_path": str(tokenizer_dir),
            "pad_token": "<|pad|>",
            "text_column": "text",
            "chunk_length": 128,
            "sentinel_tokens": [f"<extra_id_{i}>" for i in range(20)],
            "noise_density": 0.15,
            "mean_noise_span_length": 3.0,
            "num_workers": 0,
            "pin_memory": True,
        },
        "train": {
            "output_dir": str(output_dir),
            "batch_size": 2,
            "grad_accum_steps": 2,
            "learning_rate": 3e-4,
            "weight_decay": 0.1,
            "betas": [0.9, 0.95],
            "max_steps": 200,
            "eval_every": 20,
            "save_every": 10,
            "log_every": 5,
            "max_grad_norm": 1.0,
            "moe_aux_loss_coef": 0.01,
            "seed": 42,
            "device": "cuda",
            "dtype": "float16",
            "resume": None,
        },
    }

    last_commit = time.monotonic()

    def should_stop() -> bool:
        nonlocal last_commit
        now = time.monotonic()
        if now - last_commit >= 120:
            checkpoints.commit()
            last_commit = now
        return now - started_at >= 1500

    started_at = time.monotonic()
    print(
        f"GPU={torch.cuda.get_device_name(0)} | "
        f"train_examples={train_count} | validation_examples={val_count}"
    )
    try:
        result = pretrain_seq2seq(cfg, should_stop=should_stop, log=print)
    except RuntimeError as exc:
        if "stopped by request" not in str(exc):
            checkpoints.commit()
            raise
        result = {
            "status": "time_budget_stop",
            "latest": str(output_dir / "latest.pt"),
        }
    checkpoints.commit()
    summary = {
        "result": result,
        "gpu": torch.cuda.get_device_name(0),
        "train_examples": train_count,
        "validation_examples": val_count,
        "checkpoint_dir": str(output_dir),
        "resumable": (output_dir / "latest.pt").exists(),
    }
    (output_dir / "trial_summary.json").write_text(json.dumps(summary, indent=2))
    checkpoints.commit()
    print(json.dumps(summary, indent=2))
    return summary


@app.local_entrypoint()
def main() -> None:
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError(
            "Set HF_TOKEN in the local environment (for example from Colab Secrets) "
            "before running this command."
        )
    result = train_trial.remote()
    print(json.dumps(result, indent=2))
