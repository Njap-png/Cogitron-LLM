"""64-pair overfit diagnostic for the Cogitron 96K Nano tokenizer/model.

The tokenizer is first uploaded from Colab to the private model repository under
tokenizers/cogitron-bpe-96k. This job uses only the pinned training split.
Run: modal run scripts/modal_seq2seq_96k_nano_overfit.py
"""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import modal

APP_NAME = "cogitron-96k-nano-overfit"
VOLUME_NAME = "cogitron-seq2seq-checkpoints"
DATASET_REPO = "teddyoas/cogitron-lexical-data"
DATASET_REVISION = "55b9f8e2cc4668cdc0459c06a1fed766276cf034"
DATASET_DIR = "versions/quality-v3/lexical_examples_cc_by_4.0"
TOKENIZER_REPO = "teddyoas/Cogitron-Lexical-v1"
TOKENIZER_PATH = "tokenizers/cogitron-bpe-96k"

app = modal.App(APP_NAME)
checkpoints = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.5", "numpy>=1.24", "datasets>=2.16",
        "tokenizers>=0.15", "transformers>=4.38", "huggingface_hub>=0.25",
    )
    .env({"PYTHONPATH": "/root/src"})
    .add_local_dir("src", remote_path="/root/src", copy=True)
)


@app.function(
    image=image, gpu="T4", timeout=2400, cpu=2, memory=8192,
    volumes={"/checkpoints": checkpoints},
    secrets=[modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})],
)
def run_diagnostic() -> dict:
    import torch
    import torch.nn.functional as F
    from huggingface_hub import hf_hub_download, snapshot_download

    from cogitron.data.seq2seq_pairs import (
        PromptResponseCollator,
        PromptResponseDataset,
    )
    from cogitron.data.tokenizer import CogitronTokenizer
    from cogitron.model.seq2seq import CogitronSeq2Seq
    from cogitron.train.seq2seq_supervised import train_supervised

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN missing")
    if not torch.cuda.is_available():
        raise RuntimeError("Modal T4 CUDA is unavailable")

    started = time.monotonic()
    work = Path("/tmp/cogitron-96k-nano-overfit")
    work.mkdir(parents=True, exist_ok=True)
    tokenizer_root = Path(snapshot_download(
        repo_id=TOKENIZER_REPO,
        repo_type="model",
        allow_patterns=[f"{TOKENIZER_PATH}/*"],
        token=token,
    ))
    tokenizer_dir = tokenizer_root / TOKENIZER_PATH
    tokenizer = CogitronTokenizer.load(tokenizer_dir)
    eos_id = int(tokenizer.eos_token_id)
    pad_id = int(tokenizer.pad_token_id)
    if tokenizer.vocab_size != 96001:
        raise RuntimeError(f"Expected 96,001 vocabulary entries including PAD; got {tokenizer.vocab_size}")
    if eos_id != 0 or pad_id != 96000 or eos_id == pad_id:
        raise RuntimeError(f"Unexpected special-token IDs: EOS={eos_id}, PAD={pad_id}")

    source = hf_hub_download(
        repo_id=DATASET_REPO, repo_type="dataset",
        filename=f"{DATASET_DIR}/train.jsonl",
        revision=DATASET_REVISION, token=token,
    )
    rng = random.Random(20261220)
    selected: list[dict] = []
    eligible_seen = 0
    with open(source, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            prompt = str(row.get("prompt", "")).strip()
            response = str(row.get("response", "")).strip()
            if not row.get("training_eligible", False) or not prompt or not response:
                continue
            eligible_seen += 1
            item = {"prompt": prompt, "response": response, "training_eligible": True}
            if len(selected) < 64:
                selected.append(item)
            else:
                index = rng.randrange(eligible_seen)
                if index < 64:
                    selected[index] = item
    if len(selected) != 64:
        raise RuntimeError(f"Expected 64 eligible training pairs, found {len(selected)}")

    pair_path = work / "train64.jsonl"
    pair_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected),
        encoding="utf-8",
    )
    output_dir = Path("/checkpoints/seq2seq_96k_nano_overfit_v1")
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model": {
            "emb_dim": 128, "n_heads": 4, "n_kv_heads": 2,
            "encoder_layers": 2, "decoder_layers": 2, "ffn_dim": 512,
            "max_source_length": 256, "max_target_length": 256,
            "drop_rate": 0.0, "use_rope": True,
            "tie_embeddings": True, "scale_tied_embeddings": True,
            "moe_experts": 0, "router_z_loss_coef": 0.001,
        },
        "data": {
            "tokenizer_path": str(tokenizer_dir),
            "train_path": str(pair_path), "val_path": str(pair_path),
            "pad_token": "<|pad|>", "num_workers": 0,
        },
        "train": {
            "output_dir": str(output_dir), "batch_size": 2, "eval_batch_size": 8,
            "grad_accum_steps": 1, "learning_rate": 0.0003,
            "weight_decay": 0.0, "betas": [0.9, 0.95],
            "max_steps": 1000, "eval_every": 100, "save_every": 100,
            "log_every": 100, "max_grad_norm": 1.0,
            "moe_aux_loss_coef": 0.01, "seed": 20261220,
            "device": "cuda", "dtype": "float16",
        },
    }

    def log(message: str) -> None:
        print(message, flush=True)

    log(
        f"GPU={torch.cuda.get_device_name(0)} | examples=64 | "
        f"vocab={tokenizer.vocab_size} | EOS={eos_id} | PAD={pad_id}"
    )
    training = train_supervised(cfg, log=log)

    checkpoint_path = output_dir / "latest.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = CogitronSeq2Seq(checkpoint["model_cfg"]).cuda().eval()
    model.load_state_dict(checkpoint["model_state"])
    dataset = PromptResponseDataset(
        str(pair_path), tokenizer,
        max_source_length=model.max_source_length,
        max_target_length=model.max_target_length,
    )
    collator = PromptResponseCollator(
        pad_token_id=pad_id,
        decoder_start_token_id=checkpoint["decoder_start_token_id"],
    )
    batch = collator([dataset[i] for i in range(len(dataset))])
    batch = {key: value.cuda() for key, value in batch.items()}
    with torch.no_grad():
        logits = model(
            batch["input_ids"], batch["decoder_input_ids"],
            batch["attention_mask"], batch["decoder_attention_mask"],
        )["logits"]
        labels = batch["labels"]
        valid = labels.ne(-100)
        total_tokens = int(valid.sum().item())
        teacher_forced_correct = int((logits.argmax(-1).eq(labels) & valid).sum().item())
        teacher_forced_loss = float(F.cross_entropy(
            logits.flatten(0, 1), labels.flatten(), ignore_index=-100,
        ).item())

    generations = []
    for row in selected[:8]:
        source_ids = tokenizer.encode(row["prompt"], max_length=model.max_source_length)
        source_tensor = torch.tensor([source_ids], dtype=torch.long, device="cuda")
        source_mask = torch.ones_like(source_tensor, dtype=torch.bool)
        with torch.no_grad():
            memory, _ = model.encode(source_tensor, source_mask)
            generated = [int(checkpoint["decoder_start_token_id"])]
            for _ in range(model.max_target_length):
                decoder_ids = torch.tensor([generated], dtype=torch.long, device="cuda")
                decoder_mask = torch.ones_like(decoder_ids, dtype=torch.bool)
                next_logits, _ = model.decode(decoder_ids, memory, source_mask, decoder_mask)
                next_id = int(next_logits[0, -1].argmax().item())
                if next_id in (pad_id, eos_id):
                    break
                generated.append(next_id)
        generations.append({
            "prompt": row["prompt"], "reference": row["response"],
            "generated": tokenizer.decode(generated[1:]),
        })

    report = {
        "experiment": "Cogitron 96K Nano 64-pair supervised overfit v1",
        "dataset_split": "train only",
        "dataset_revision": DATASET_REVISION,
        "tokenizer_repo": TOKENIZER_REPO,
        "tokenizer_path": TOKENIZER_PATH,
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "eos_token_id": eos_id,
        "pad_token_id": pad_id,
        "pad_eos_distinct": pad_id != eos_id,
        "model_config": cfg["model"],
        "eligible_rows_scanned": eligible_seen,
        "overfit_examples": len(dataset),
        "training": training,
        "gpu": torch.cuda.get_device_name(0),
        "teacher_forced_loss": teacher_forced_loss,
        "teacher_forced_token_accuracy": teacher_forced_correct / max(total_tokens, 1),
        "teacher_forced_tokens": total_tokens,
        "generation_sample_count": len(generations),
        "unique_generated_answers": len({item["generated"].strip() for item in generations}),
        "generations": generations,
        "elapsed_seconds": round(time.monotonic() - started, 1),
        "interpretation": (
            "A successful overfit should show sharply falling train loss, high teacher-forced "
            "accuracy, and generations resembling memorized references. This is a correctness "
            "test, not evidence of generalization or production quality."
        ),
    }
    report_path = output_dir / "diagnostic_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8",
    )
    checkpoints.commit()

    # Publish the full diagnostic to the private model repo for review.
    from huggingface_hub import HfApi
    HfApi(token=token).upload_file(
        path_or_fileobj=str(report_path),
        path_in_repo="diagnostics/96k-nano-overfit-v1/diagnostic_report.json",
        repo_id=TOKENIZER_REPO,
        repo_type="model",
        commit_message="Upload Cogitron 96K Nano overfit diagnostic report",
    )
    log("DIAGNOSTIC_REPORT_UPLOADED_TO_HUGGING_FACE")
    return report


@app.local_entrypoint()
def main() -> None:
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("Set HF_TOKEN from Colab Secrets before running")
    print(json.dumps(run_diagnostic.remote(), indent=2, ensure_ascii=False))
