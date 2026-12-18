"""Matched 96K BPE vs GPT-2 tokenizer ablation for Cogitron Nano.

Uses identical train/validation reservoir samples and training settings.
Never downloads or reads the held-out test split. Run only after explicit
GPU-run approval:
    modal run scripts/modal_seq2seq_tokenizer_ablation_v1.py
"""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import modal

APP_NAME = "cogitron-tokenizer-ablation"
VOLUME_NAME = "cogitron-seq2seq-checkpoints"
DATASET_REPO = "teddyoas/cogitron-lexical-data"
DATASET_REVISION = "55b9f8e2cc4668cdc0459c06a1fed766276cf034"
DATASET_DIR = "versions/quality-v3/lexical_examples_cc_by_4.0"
MODEL_REPO = "teddyoas/Cogitron-Lexical-v1"
TOKENIZER_PATH = "tokenizers/cogitron-bpe-96k"
TRAIN_SIZE = 8000
VALIDATION_SIZE = 1000
SEED = 20261221
STEPS = 1500

app = modal.App(APP_NAME)
checkpoints = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.5", "numpy>=1.24", "datasets>=2.16", "tokenizers>=0.15",
        "transformers>=4.38", "huggingface_hub>=0.25",
    )
    .env({"PYTHONPATH": "/root/src"})
    .add_local_dir("src", remote_path="/root/src", copy=True)
)


def reservoir_jsonl(path: str, count: int, seed: int) -> tuple[list[dict], int]:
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
            if len(selected) < count:
                selected.append(item)
            else:
                index = rng.randrange(seen)
                if index < count:
                    selected[index] = item
    if len(selected) != count:
        raise RuntimeError(f"Expected {count} rows, found {len(selected)} in {path}")
    return selected, seen


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def norm(text: str) -> str:
    return " ".join(text.casefold().split())


def task_distribution(rows: list[dict]) -> dict[str, int]:
    counts = {"definitions": 0, "synonyms": 0, "antonyms": 0, "examples": 0, "other": 0}
    for row in rows:
        prompt = row["prompt"].casefold()
        if "synonym" in prompt:
            key = "synonyms"
        elif "antonym" in prompt:
            key = "antonyms"
        elif "source example" in prompt or "example illustrates" in prompt:
            key = "examples"
        elif "what does" in prompt or "what is the meaning" in prompt:
            key = "definitions"
        else:
            key = "other"
        counts[key] += 1
    return counts


def token_stats(tokenizer, rows: list[dict]) -> dict:
    prompt_lengths = [len(tokenizer.encode(row["prompt"])) for row in rows]
    response_lengths = [len(tokenizer.encode(row["response"])) + 1 for row in rows]
    def summary(values: list[int]) -> dict:
        ordered = sorted(values)
        def percentile(p: float) -> int:
            return ordered[min(int((len(ordered) - 1) * p), len(ordered) - 1)]
        return {
            "mean": round(sum(values) / max(len(values), 1), 3),
            "p50": percentile(0.50), "p90": percentile(0.90),
            "p95": percentile(0.95), "p99": percentile(0.99),
            "max": max(values),
        }
    return {
        "prompt_tokens": summary(prompt_lengths),
        "response_tokens_including_eos": summary(response_lengths),
        "total_prompt_tokens": sum(prompt_lengths),
        "total_response_tokens_including_eos": sum(response_lengths),
    }


def generate_samples(model, tokenizer, rows: list[dict], pad_id: int, eos_id: int) -> list[dict]:
    import torch
    model.eval()
    results = []
    for row in rows[:32]:
        source = torch.tensor(
            [tokenizer.encode(row["prompt"])[:model.max_source_length]],
            dtype=torch.long, device="cuda",
        )
        source_mask = torch.ones_like(source, dtype=torch.bool)
        generated = [pad_id]
        with torch.inference_mode():
            memory, _ = model.encode(source, source_mask)
            for _ in range(model.max_target_length):
                decoder_ids = torch.tensor([generated], dtype=torch.long, device="cuda")
                decoder_mask = torch.ones_like(decoder_ids, dtype=torch.bool)
                logits, _ = model.decode(decoder_ids, memory, source_mask, decoder_mask)
                next_id = int(logits[0, -1].argmax().item())
                if next_id in (pad_id, eos_id):
                    break
                generated.append(next_id)
        answer = tokenizer.decode(generated[1:]).strip()
        results.append({
            "prompt": row["prompt"], "reference": row["response"],
            "generated": answer,
            "exact_match_normalized": norm(answer) == norm(row["response"]),
        })
    return results


@app.function(
    image=image, gpu="T4", timeout=14400, cpu=4, memory=16384,
    volumes={"/checkpoints": checkpoints},
    secrets=[modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})],
)
def run_ablation() -> dict:
    import torch
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    from cogitron.data.tokenizer import CogitronTokenizer
    from cogitron.model.seq2seq import CogitronSeq2Seq
    from cogitron.train.seq2seq_supervised import train_supervised

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN missing")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    started = time.monotonic()
    work = Path("/tmp/cogitron-tokenizer-ablation-v1")
    work.mkdir(parents=True, exist_ok=True)
    tokenizer_snapshot = Path(snapshot_download(
        repo_id=MODEL_REPO, repo_type="model",
        allow_patterns=[f"{TOKENIZER_PATH}/*"], token=token,
    ))
    bpe_tokenizer = CogitronTokenizer.load(tokenizer_snapshot / TOKENIZER_PATH)
    gpt2_tokenizer = CogitronTokenizer.from_config({"backend": "tiktoken_gpt2"})
    gpt2_tokenizer.ensure_pad_token("<|pad|>")

    train_file = hf_hub_download(
        repo_id=DATASET_REPO, repo_type="dataset",
        filename=f"{DATASET_DIR}/train.jsonl", revision=DATASET_REVISION, token=token,
    )
    validation_file = hf_hub_download(
        repo_id=DATASET_REPO, repo_type="dataset",
        filename=f"{DATASET_DIR}/validation.jsonl", revision=DATASET_REVISION, token=token,
    )
    train_rows, train_seen = reservoir_jsonl(train_file, TRAIN_SIZE, SEED)
    validation_rows, validation_seen = reservoir_jsonl(
        validation_file, VALIDATION_SIZE, SEED + 1,
    )
    train_path = work / "train.jsonl"
    validation_path = work / "validation.jsonl"
    write_jsonl(train_path, train_rows)
    write_jsonl(validation_path, validation_rows)

    variants = {
        "cogitron_bpe_96k": bpe_tokenizer,
        "gpt2_bpe": gpt2_tokenizer,
    }
    report = {
        "experiment": "Cogitron Nano matched tokenizer ablation v1",
        "dataset_repo": DATASET_REPO,
        "dataset_revision": DATASET_REVISION,
        "train_sample_size": len(train_rows),
        "train_eligible_rows_scanned": train_seen,
        "validation_sample_size": len(validation_rows),
        "validation_eligible_rows_scanned": validation_seen,
        "sampling": "identical independent reservoir samples for both tokenizer arms",
        "task_distribution": {
            "train": task_distribution(train_rows),
            "validation": task_distribution(validation_rows),
        },
        "test_split_accessed": False,
        "steps_per_arm": STEPS,
        "gpu": torch.cuda.get_device_name(0),
        "arms": {},
    }

    for arm_index, (name, tokenizer) in enumerate(variants.items()):
        arm_dir = Path("/checkpoints") / f"tokenizer_ablation_v1_{name}"
        arm_dir.mkdir(parents=True, exist_ok=True)
        for stale in ("metrics.jsonl", "latest.pt", "best.pt"):
            candidate = arm_dir / stale
            if candidate.exists():
                candidate.unlink()
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        model_cfg = {
            "emb_dim": 128, "n_heads": 4, "n_kv_heads": 2,
            "encoder_layers": 2, "decoder_layers": 2, "ffn_dim": 512,
            "max_source_length": 256, "max_target_length": 256,
            "drop_rate": 0.05, "use_rope": True, "tie_embeddings": True,
            "scale_tied_embeddings": True, "moe_experts": 0,
            "router_z_loss_coef": 0.001,
        }
        pad_id = tokenizer.ensure_pad_token("<|pad|>")
        eos_id = int(tokenizer.eos_token_id)
        cfg = {
            "model": model_cfg,
            "data": {
                "tokenizer_path": str(work / f"tokenizer_{name}"),
                "train_path": str(train_path), "val_path": str(validation_path),
                "pad_token": "<|pad|>", "num_workers": 0,
            },
            "train": {
                "output_dir": str(arm_dir), "batch_size": 2, "eval_batch_size": 16,
                "grad_accum_steps": 1, "learning_rate": 0.0003,
                "weight_decay": 0.01, "betas": [0.9, 0.95],
                "max_steps": STEPS, "eval_every": 100, "save_every": 100,
                "log_every": 100, "max_grad_norm": 1.0,
                "moe_aux_loss_coef": 0.01, "seed": SEED,
                "warmup_steps": 75, "scheduler": "cosine",
                "device": "cuda", "dtype": "float16",
            },
        }
        tokenizer.save(cfg["data"]["tokenizer_path"])
        print(f"START ARM {name}: vocab={tokenizer.vocab_size}", flush=True)
        training = train_supervised(cfg)
        best_path = arm_dir / "best.pt"
        checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
        model_cfg["vocab_size"] = tokenizer.vocab_size
        model = CogitronSeq2Seq(checkpoint["model_cfg"]).cuda().eval()
        model.load_state_dict(checkpoint["model_state"])
        generations = generate_samples(
            model, tokenizer, validation_rows, pad_id, eos_id,
        )
        history_path = arm_dir / "metrics.jsonl"
        history = [
            json.loads(line) for line in history_path.read_text().splitlines() if line.strip()
        ]
        arm_report = {
            "tokenizer_vocab_size": tokenizer.vocab_size,
            "eos_token_id": eos_id, "pad_token_id": pad_id,
            "train_tokenization": token_stats(tokenizer, train_rows),
            "validation_tokenization": token_stats(tokenizer, validation_rows),
            "training": training,
            "best_checkpoint_step": checkpoint["step"],
            "best_validation_metrics": checkpoint["metrics"],
            "validation_history": history,
            "generation_count": len(generations),
            "generation_exact_matches": sum(x["exact_match_normalized"] for x in generations),
            "generation_unique_answers": len({norm(x["generated"]) for x in generations}),
            "generations": generations,
        }
        report["arms"][name] = arm_report
        torch.save(
            {"model_cfg": checkpoint["model_cfg"], "model_state": checkpoint["model_state"],
             "pad_token_id": pad_id, "eos_token_id": eos_id},
            arm_dir / "model_weights.pt",
        )
        del model
        torch.cuda.empty_cache()

    report["elapsed_seconds"] = round(time.monotonic() - started, 1)
    report_path = work / "diagnostic_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    api = HfApi(token=token)
    remote_root = "experiments/tokenizer-ablation-v1"
    api.upload_file(
        path_or_fileobj=str(report_path), path_in_repo=f"{remote_root}/diagnostic_report.json",
        repo_id=MODEL_REPO, repo_type="model",
    )
    for name in variants:
        arm_dir = Path("/checkpoints") / f"tokenizer_ablation_v1_{name}"
        remote = f"{remote_root}/{name}"
        for filename in ("metrics.jsonl", "best.pt", "model_weights.pt", "config.json"):
            source = arm_dir / filename
            if source.exists():
                api.upload_file(
                    path_or_fileobj=str(source), path_in_repo=f"{remote}/{filename}",
                    repo_id=MODEL_REPO, repo_type="model",
                )
    checkpoints.commit()
    print(json.dumps({
        "report": report,
        "hugging_face_path": remote_root,
    }, ensure_ascii=False), flush=True)
    return report


@app.local_entrypoint()
def main() -> None:
    result = run_ablation.remote()
    print(json.dumps(result, indent=2, ensure_ascii=False))
