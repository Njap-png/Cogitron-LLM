"""96K Nano supervised generalization v3 with task/EOS diagnostics with a fuller training pass and best-checkpoint evaluation.

Uses an independent reservoir sample from train and validation. The test split is
never downloaded or read. Run only after explicit GPU-run approval:
    modal run scripts/modal_seq2seq_96k_nano_generalization_v2.py
"""
from __future__ import annotations

import json
import os
from collections import Counter
import random
import time
from pathlib import Path

import modal

APP_NAME = "cogitron-96k-nano-generalization-v3"
VOLUME_NAME = "cogitron-seq2seq-checkpoints"
DATASET_REPO = "teddyoas/cogitron-lexical-data"
DATASET_REVISION = "55b9f8e2cc4668cdc0459c06a1fed766276cf034"
DATASET_DIR = "versions/quality-v3/lexical_examples_cc_by_4.0"
MODEL_REPO = "teddyoas/Cogitron-Lexical-v1"
TOKENIZER_PATH = "tokenizers/cogitron-bpe-96k"
TRAIN_SAMPLE_SIZE = 8000
VALIDATION_SAMPLE_SIZE = 1000
SEED = 20261221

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


def reservoir_jsonl(path: str, sample_size: int, seed: int) -> tuple[list[dict], int]:
    """Uniformly sample eligible prompt/response pairs without loading the full file."""
    rng = random.Random(seed)
    selected: list[dict] = []
    eligible_seen = 0
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            prompt = str(row.get("prompt", "")).strip()
            response = str(row.get("response", "")).strip()
            if not row.get("training_eligible", False) or not prompt or not response:
                continue
            eligible_seen += 1
            item = {
                "prompt": prompt,
                "response": response,
                "training_eligible": True,
            }
            if len(selected) < sample_size:
                selected.append(item)
            else:
                index = rng.randrange(eligible_seen)
                if index < sample_size:
                    selected[index] = item
    if len(selected) != sample_size:
        raise RuntimeError(
            f"Requested {sample_size} eligible rows from {path}; got {len(selected)}"
        )
    return selected, eligible_seen


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def normalize(text: str) -> str:
    return " ".join(text.casefold().split())


@app.function(
    image=image, gpu="T4", timeout=10800, cpu=8, memory=16384,
    volumes={"/checkpoints": checkpoints},
    secrets=[modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})],
)
def run_experiment() -> dict:
    import torch
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    from cogitron.data.tokenizer import CogitronTokenizer
    from cogitron.data.seq2seq_pairs import task_family
    from cogitron.model.seq2seq import CogitronSeq2Seq
    from cogitron.train.seq2seq_supervised import train_supervised

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN missing")
    if not torch.cuda.is_available():
        raise RuntimeError("Modal T4 CUDA is unavailable")

    started = time.monotonic()
    work = Path("/tmp/cogitron-96k-nano-generalization-v3")
    work.mkdir(parents=True, exist_ok=True)
    tokenizer_root = Path(snapshot_download(
        repo_id=MODEL_REPO,
        repo_type="model",
        allow_patterns=[f"{TOKENIZER_PATH}/*"],
        token=token,
    ))
    tokenizer_dir = tokenizer_root / TOKENIZER_PATH
    tokenizer = CogitronTokenizer.load(tokenizer_dir)
    eos_id = int(tokenizer.eos_token_id)
    pad_id = int(tokenizer.pad_token_id)
    if tokenizer.vocab_size != 96001 or eos_id != 0 or pad_id != 96000 or eos_id == pad_id:
        raise RuntimeError(
            f"Unexpected tokenizer contract: vocab={tokenizer.vocab_size}, "
            f"EOS={eos_id}, PAD={pad_id}"
        )

    train_source = hf_hub_download(
        repo_id=DATASET_REPO, repo_type="dataset",
        filename=f"{DATASET_DIR}/train.jsonl",
        revision=DATASET_REVISION, token=token,
    )
    validation_source = hf_hub_download(
        repo_id=DATASET_REPO, repo_type="dataset",
        filename=f"{DATASET_DIR}/validation.jsonl",
        revision=DATASET_REVISION, token=token,
    )
    train_rows, train_eligible_seen = reservoir_jsonl(
        train_source, TRAIN_SAMPLE_SIZE, SEED
    )
    validation_rows, validation_eligible_seen = reservoir_jsonl(
        validation_source, VALIDATION_SAMPLE_SIZE, SEED + 1
    )
    train_path = work / "train_8000.jsonl"
    validation_path = work / "validation_1000.jsonl"
    write_jsonl(train_path, train_rows)
    write_jsonl(validation_path, validation_rows)
    train_task_family_counts = dict(Counter(task_family(row["prompt"]) for row in train_rows))
    validation_task_family_counts = dict(Counter(task_family(row["prompt"]) for row in validation_rows))

    output_dir = Path("/checkpoints/seq2seq_96k_nano_generalization_v3")
    output_dir.mkdir(parents=True, exist_ok=True)
    for stale in ("metrics.jsonl", "latest.pt", "best.pt"):
        candidate = output_dir / stale
        if candidate.exists():
            candidate.unlink()

    model_cfg = {
        "emb_dim": 128, "n_heads": 4, "n_kv_heads": 2,
        "encoder_layers": 2, "decoder_layers": 2, "ffn_dim": 512,
        "max_source_length": 256, "max_target_length": 256,
        "drop_rate": 0.05, "use_rope": True,
        "tie_embeddings": True, "scale_tied_embeddings": True,
        "moe_experts": 0, "router_z_loss_coef": 0.001,
    }
    cfg = {
        "model": model_cfg,
        "data": {
            "tokenizer_path": str(tokenizer_dir),
            "train_path": str(train_path),
            "val_path": str(validation_path),
            "pad_token": "<|pad|>", "num_workers": 4,
        },
        "train": {
            "output_dir": str(output_dir),
            "batch_size": 4, "eval_batch_size": 16,
            "grad_accum_steps": 1, "learning_rate": 0.00015,
            "weight_decay": 0.01, "betas": [0.9, 0.95],
            "max_steps": 3000, "eval_every": 100, "save_every": 100,
            "log_every": 100, "max_grad_norm": 1.0,
            "moe_aux_loss_coef": 0.01, "seed": SEED,
            "warmup_steps": 150, "scheduler": "cosine",
            "device": "cuda", "dtype": "float16",
        },
    }

    def log(message: str) -> None:
        print(message, flush=True)

    log(
        f"GPU={torch.cuda.get_device_name(0)} | CPU cores=8 | loader workers=4 | train={len(train_rows)} "
        f"| validation={len(validation_rows)} | vocab={tokenizer.vocab_size}"
    )
    training = train_supervised(cfg, log=log)

    checkpoint_path = output_dir / "best.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = CogitronSeq2Seq(checkpoint["model_cfg"]).cuda().eval()
    model.load_state_dict(checkpoint["model_state"])
    generations = []
    # Round-robin up to eight examples per family for a balanced qualitative sample.
    rows_by_family: dict[str, list[dict]] = {}
    for row in validation_rows:
        rows_by_family.setdefault(task_family(row["prompt"]), []).append(row)
    generation_rows = []
    for index in range(8):
        for family in sorted(rows_by_family):
            if index < len(rows_by_family[family]):
                generation_rows.append(rows_by_family[family][index])
    generation_rows = generation_rows[:32]
    for row in generation_rows:
        source_ids = tokenizer.encode(row["prompt"])[:model.max_source_length]
        source_tensor = torch.tensor([source_ids], dtype=torch.long, device="cuda")
        source_mask = torch.ones_like(source_tensor, dtype=torch.bool)
        generated = [int(checkpoint["decoder_start_token_id"])]
        termination_reason = "max_length"
        with torch.inference_mode():
            memory, _ = model.encode(source_tensor, source_mask)
            for _ in range(model.max_target_length):
                decoder_ids = torch.tensor([generated], dtype=torch.long, device="cuda")
                decoder_mask = torch.ones_like(decoder_ids, dtype=torch.bool)
                next_logits, _ = model.decode(
                    decoder_ids, memory, source_mask, decoder_mask
                )
                next_id = int(next_logits[0, -1].argmax().item())
                if next_id == eos_id:
                    termination_reason = "eos"
                    break
                if next_id == pad_id:
                    termination_reason = "pad"
                    break
                generated.append(next_id)
        answer = tokenizer.decode(generated[1:]).strip()
        generations.append({
            "task_family": task_family(row["prompt"]),
            "prompt": row["prompt"],
            "reference": row["response"],
            "generated": answer,
            "generated_tokens": len(generated) - 1,
            "termination_reason": termination_reason,
            "exact_match_normalized": normalize(answer) == normalize(row["response"]),
        })

    metrics_history = []
    metrics_path = output_dir / "metrics.jsonl"
    if metrics_path.exists():
        metrics_history = [
            json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    final_validation = training.get("validation", {})
    exact_matches = sum(item["exact_match_normalized"] for item in generations)
    unique_answers = len({normalize(item["generated"]) for item in generations})

    report = {
        "experiment": "Cogitron 96K Nano supervised generalization v3",
        "dataset_repo": DATASET_REPO,
        "dataset_revision": DATASET_REVISION,
        "train_split_used": True,
        "validation_split_used": True,
        "test_split_accessed": False,
        "train_sample_size": len(train_rows),
        "train_eligible_rows_scanned": train_eligible_seen,
        "validation_sample_size": len(validation_rows),
        "validation_eligible_rows_scanned": validation_eligible_seen,
        "train_task_family_counts": train_task_family_counts,
        "validation_task_family_counts": validation_task_family_counts,
        "sampling": "independent uniform reservoir samples; seeds train=20261221, validation=20261222",
        "tokenizer_repo": MODEL_REPO,
        "tokenizer_path": TOKENIZER_PATH,
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "eos_token_id": eos_id,
        "pad_token_id": pad_id,
        "model_config": model_cfg,
        "training": training,
        "training_recipe": {
            "batch_size": 4, "optimizer_steps": 3000,
            "learning_rate_peak": 0.00015, "warmup_steps": 150,
            "scheduler": "cosine", "checkpoint_for_generation": "best.pt",
            "modal_cpu_cores": 8, "dataloader_workers": 4,
        },
        "final_step_validation_metrics": final_validation,
        "best_checkpoint_step": checkpoint["step"],
        "best_validation_metrics": checkpoint["metrics"],
        "validation_history": metrics_history,
        "generation_sample_count": len(generations),
        "generation_exact_matches": exact_matches,
        "generation_exact_match_rate": exact_matches / max(len(generations), 1),
        "unique_generated_answers": unique_answers,
        "generation_unique_rate": unique_answers / max(len(generations), 1),
        "generation_termination_counts": dict(Counter(item["termination_reason"] for item in generations)),
        "generation_task_family_counts": dict(Counter(item["task_family"] for item in generations)),
        "mean_generated_tokens": sum(item["generated_tokens"] for item in generations) / max(len(generations), 1),
        "generations": generations,
        "gpu": torch.cuda.get_device_name(0),
        "elapsed_seconds": round(time.monotonic() - started, 1),
        "interpretation": (
            "This is a small-sample generalization experiment, not a production benchmark. "
            "Validation metrics are measured on a separate validation split. The 32 greedy "
            "generations are a qualitative sample. The held-out test split remains untouched."
        ),
    }
    report_path = output_dir / "diagnostic_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / "experiment_config.json").write_text(
        json.dumps(cfg, indent=2), encoding="utf-8"
    )
    # Publish model weights without the optimizer state to reduce artifact size.
    model_only_path = output_dir / "model_weights.pt"
    torch.save(
        {"model_cfg": checkpoint["model_cfg"], "model_state": checkpoint["model_state"],
         "pad_token_id": pad_id, "eos_token_id": eos_id,
         "decoder_start_token_id": checkpoint["decoder_start_token_id"]},
        model_only_path,
    )
    checkpoints.commit()

    api = HfApi(token=token)
    artifact_path = "experiments/96k-nano-generalization-v3"
    for local_path, remote_name in (
        (report_path, "diagnostic_report.json"),
        (metrics_path, "metrics.jsonl"),
        (output_dir / "experiment_config.json", "experiment_config.json"),
        (model_only_path, "model_weights.pt"),
    ):
        api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=f"{artifact_path}/{remote_name}",
            repo_id=MODEL_REPO, repo_type="model",
            commit_message="Upload Cogitron 96K Nano generalization v3 diagnostic artifacts",
        )
    log("GENERALIZATION_V3_REPORT_METRICS_CONFIG_AND_BEST_WEIGHTS_UPLOADED_TO_HUGGING_FACE")
    return report


@app.local_entrypoint()
def main() -> None:
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("Set HF_TOKEN from Colab Secrets before running")
    print(json.dumps(run_experiment.remote(), indent=2, ensure_ascii=False))
