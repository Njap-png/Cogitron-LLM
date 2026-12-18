"""Held-out evaluation for the saved Cogitron encoder-decoder trial.

Run from the repository root:
    modal run scripts/modal_seq2seq_evaluate.py

Reads the existing checkpoint volume and never updates model weights.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import modal

APP_NAME = "cogitron-seq2seq-evaluation"
VOLUME_NAME = "cogitron-seq2seq-checkpoints"
DATASET_REPO = "teddyoas/cogitron-lexical-data"
DATASET_REVISION = "55b9f8e2cc4668cdc0459c06a1fed766276cf034"
DATASET_DIR = "versions/quality-v3/lexical_examples_cc_by_4.0"
CHECKPOINT_DIR = Path("/checkpoints/seq2seq_dense_trial")

app = modal.App(APP_NAME)
checkpoints = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)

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
def evaluate_trial() -> dict:
    import torch
    from torch.utils.data import DataLoader
    from huggingface_hub import hf_hub_download

    from cogitron.data.span_corruption import (
        SpanCorruptionCollator,
        build_span_corruption_dataset,
    )
    from cogitron.data.tokenizer import CogitronTokenizer
    from cogitron.model.seq2seq import CogitronSeq2Seq
    from cogitron.train.seq2seq_pretrain import evaluate_seq2seq, generate_seq2seq

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN was not provided to the Modal function")
    if not torch.cuda.is_available():
        raise RuntimeError("Evaluation function did not receive a CUDA GPU")

    checkpoint_path = CHECKPOINT_DIR / "latest.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Training checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("model_state"), dict):
        raise ValueError("Invalid encoder-decoder checkpoint")

    tokenizer_dir = CHECKPOINT_DIR / "tokenizer"
    tokenizer = CogitronTokenizer.load(tokenizer_dir)
    model_cfg = dict(checkpoint["model_cfg"])
    model = CogitronSeq2Seq.from_config(model_cfg)
    model.load_state_dict(checkpoint["model_state"])
    device = torch.device("cuda")
    model.to(device)
    model.eval()

    work = Path("/tmp/cogitron-heldout-eval")
    work.mkdir(parents=True, exist_ok=True)
    test_source = hf_hub_download(
        repo_id=DATASET_REPO,
        repo_type="dataset",
        filename=f"{DATASET_DIR}/test.jsonl",
        revision=DATASET_REVISION,
        token=token,
    )
    test_path = work / "test.jsonl"
    eligible_count = 0
    with open(test_source, encoding="utf-8") as source, test_path.open("w", encoding="utf-8") as destination:
        for line in source:
            row = json.loads(line)
            if not row.get("training_eligible", False):
                continue
            prompt = str(row.get("prompt", "")).strip()
            response = str(row.get("response", "")).strip()
            if not prompt or not response:
                continue
            destination.write(json.dumps({"text": f"{prompt}\\n{response}"}, ensure_ascii=False) + "\\n")
            eligible_count += 1
            if eligible_count >= 2000:
                break
    if eligible_count == 0:
        raise RuntimeError("No eligible examples found in the held-out test split")

    data = build_span_corruption_dataset(
        str(test_path),
        tokenizer,
        text_column="text",
        chunk_length=int(model_cfg["max_source_length"]),
    )
    sentinel_ids = [int(value) for value in checkpoint["sentinel_token_ids"]]
    eos_id = int(tokenizer.eos_token_id)
    collator = SpanCorruptionCollator(
        sentinel_token_ids=sentinel_ids,
        eos_token_id=eos_id,
        pad_token_id=eos_id,
        decoder_start_token_id=eos_id,
        noise_density=0.15,
        mean_noise_span_length=3.0,
        max_source_length=int(model_cfg["max_source_length"]),
        max_target_length=int(model_cfg["max_target_length"]),
        vocab_size=tokenizer.vocab_size,
        generator=torch.Generator().manual_seed(20261218),
    )
    loader = DataLoader(data, batch_size=8, shuffle=False, drop_last=False, collate_fn=collator)
    metrics = evaluate_seq2seq(
        model, loader, device, dtype=torch.float16, max_batches=len(loader)
    )

    # Show three denoising reconstructions. These are span-completion outputs,
    # not instruction-following responses.
    sample_items = [data[index] for index in range(min(3, len(data)))]
    sample_batch = collator(sample_items)
    source_ids = sample_batch["input_ids"].to(device)
    source_mask = sample_batch["attention_mask"].to(device)
    generated = generate_seq2seq(
        model,
        source_ids,
        decoder_start_token_id=eos_id,
        eos_token_id=eos_id,
        attention_mask=source_mask,
        max_new_tokens=int(model_cfg["max_target_length"]) - 1,
    )
    samples = []
    for index in range(len(sample_items)):
        source_tokens = source_batch_ids = sample_batch["input_ids"][index].tolist()
        source_tokens = [value for value, keep in zip(source_tokens, sample_batch["attention_mask"][index].tolist()) if keep]
        target_tokens = [value for value in sample_batch["labels"][index].tolist() if value != -100]
        generated_tokens = generated[index].tolist()[1:]
        samples.append({
            "corrupted_input": tokenizer.decode(source_tokens),
            "reference_missing_spans": tokenizer.decode(target_tokens),
            "generated_missing_spans": tokenizer.decode(generated_tokens),
        })

    summary = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_step": int(checkpoint.get("step", -1)),
        "checkpoint_tokens_seen": int(checkpoint.get("tokens_seen", 0)),
        "gpu": torch.cuda.get_device_name(0),
        "test_examples_used": eligible_count,
        "test_token_chunks": len(data),
        "batch_size": 8,
        "denoising_loss": metrics["loss"],
        "denoising_perplexity": math.exp(metrics["loss"]) if metrics["loss"] < 20 else None,
        "aux_loss": metrics["aux_loss"],
        "samples": samples,
        "note": "Held-out span-corruption evaluation on the first 2,000 eligible test examples; not instruction-following evaluation.",
    }
    result_path = CHECKPOINT_DIR / "heldout_evaluation.json"
    result_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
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
    result = evaluate_trial.remote()
    print(json.dumps(result, indent=2))
