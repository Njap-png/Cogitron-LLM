"""Decode-only V3 audit: compare greedy and repetition-aware decoding on validation rows.

This script never trains and never downloads or accesses the protected test split.
"""
from __future__ import annotations

import json
import os
import random
import re
from collections import Counter
from pathlib import Path

import modal
import torch

APP_NAME = "cogitron-v3-generation-audit"
MODEL_REPO = "teddyoas/Cogitron-Lexical-v1"
DATASET_REPO = "teddyoas/cogitron-lexical-data"
DATASET_REVISION = "55b9f8e2cc4668cdc0459c06a1fed766276cf034"
DATASET_DIR = "versions/quality-v3/lexical_examples_cc_by_4.0"
TOKENIZER_PATH = "tokenizers/cogitron-bpe-96k"
CHECKPOINT = "experiments/96k-nano-generalization-v3-modal-t4/best.pt"
OUTPUT_PATH = "diagnostics/v3-generation-decoding-audit/report.json"
VALIDATION_RESERVOIR_SIZE = 1_000
SAMPLE_SIZE = 64
SAMPLE_SEED = 20261225
MAX_NEW_TOKENS = 256

app = modal.App(APP_NAME)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch>=2.5", "numpy>=1.24", "tokenizers==0.22.1",
                 "transformers==4.57.1", "huggingface_hub==0.36.0",
                 "datasets>=2.16")
    .env({"PYTHONPATH": "/root/src", "PYTHONUNBUFFERED": "1"})
    .add_local_dir("src", remote_path="/root/src", copy=True)
)


def reservoir_jsonl(path: str, count: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    selected, seen = [], 0
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("split") != "validation":
                raise ValueError("Validation file contains a non-validation row")
            if row.get("training_eligible") is not True:
                continue
            prompt = str(row.get("prompt", "")).strip()
            response = str(row.get("response", "")).strip()
            if not prompt or not response:
                continue
            seen += 1
            item = {"prompt": prompt, "response": response}
            if len(selected) < count:
                selected.append(item)
            else:
                j = rng.randrange(seen)
                if j < count:
                    selected[j] = item
    if len(selected) != count:
        raise RuntimeError(f"Expected {count} validation rows, got {len(selected)}")
    return selected


def norm(s: str) -> str:
    return " ".join(s.casefold().split())


def word_f1(pred: str, ref: str) -> float:
    p, r = norm(pred).split(), norm(ref).split()
    if not p or not r:
        return float(p == r)
    common = sum((Counter(p) & Counter(r)).values())
    precision, recall = common / len(p), common / len(r)
    return 2 * precision * recall / max(precision + recall, 1e-12)


def repeated_bigram_ratio(tokens: list[int]) -> float:
    pairs = list(zip(tokens, tokens[1:]))
    return 0.0 if not pairs else 1.0 - len(set(pairs)) / len(pairs)


def block_repeated_ngram(generated: list[int], logits, n: int) -> None:
    if n <= 1 or len(generated) < n - 1:
        return
    prefix = tuple(generated[-(n - 1):])
    banned = set()
    for i in range(len(generated) - n + 1):
        if tuple(generated[i:i+n-1]) == prefix:
            banned.add(generated[i+n-1])
    if banned:
        logits[list(banned)] = torch.finfo(logits.dtype).min


def decode_one(model, tokenizer, prompt: str, mode: str, seed: int) -> dict:
    source_ids = tokenizer.encode(prompt)[:model.max_source_length]
    source = torch.tensor([source_ids], dtype=torch.long, device="cuda")
    source_mask = torch.ones_like(source, dtype=torch.bool)
    generated = []
    full_decoder = [int(tokenizer.pad_token_id)]
    termination = "max_length"
    generator = torch.Generator(device="cuda").manual_seed(seed)
    with torch.inference_mode():
        memory, _ = model.encode(source, source_mask)
        for _ in range(min(MAX_NEW_TOKENS, model.max_target_length)):
            decoder = torch.tensor([full_decoder], dtype=torch.long, device="cuda")
            decoder_mask = torch.ones_like(decoder, dtype=torch.bool)
            logits, _ = model.decode(decoder, memory, source_mask, decoder_mask)
            scores = logits[0, -1].float().clone()
            if mode in ("rep_penalty", "combined"):
                penalty = 1.2
                for token_id in set(generated):
                    if scores[token_id] > 0:
                        scores[token_id] /= penalty
                    else:
                        scores[token_id] *= penalty
            if mode == "no_repeat_bigram":
                block_repeated_ngram(generated, scores, 2)
            elif mode == "combined":
                block_repeated_ngram(generated, scores, 3)
            if mode == "top_p_sample":
                scores = scores / 0.8
                sorted_scores, sorted_idx = torch.sort(scores, descending=True)
                probs = torch.softmax(sorted_scores, dim=-1)
                cumulative = torch.cumsum(probs, dim=-1)
                remove = cumulative - probs > 0.90
                sorted_scores[remove] = torch.finfo(sorted_scores.dtype).min
                filtered = torch.full_like(scores, torch.finfo(scores.dtype).min)
                filtered[sorted_idx] = sorted_scores
                probs = torch.softmax(filtered, dim=-1)
                next_id = int(torch.multinomial(probs, 1, generator=generator).item())
            else:
                next_id = int(torch.argmax(scores).item())
            if next_id == int(tokenizer.eos_token_id):
                termination = "eos"
                break
            if next_id == int(tokenizer.pad_token_id):
                termination = "pad"
                break
            generated.append(next_id)
            full_decoder.append(next_id)
    return {
        "text": tokenizer.decode(generated).strip(),
        "tokens": generated,
        "generated_tokens": len(generated),
        "termination_reason": termination,
    }


def summarize(rows: list[dict]) -> dict:
    return {
        "samples": len(rows),
        "exact_matches": sum(norm(x["generated"]) == norm(x["reference"]) for x in rows),
        "unique_answers": len({norm(x["generated"]) for x in rows}),
        "mean_generated_tokens": sum(x["generated_tokens"] for x in rows) / max(len(rows), 1),
        "mean_word_f1": sum(word_f1(x["generated"], x["reference"]) for x in rows) / max(len(rows), 1),
        "mean_repeated_bigram_ratio": sum(repeated_bigram_ratio(x["tokens"]) for x in rows) / max(len(rows), 1),
        "termination_counts": {
            k: sum(x["termination_reason"] == k for x in rows)
            for k in sorted({x["termination_reason"] for x in rows})
        },
    }


@app.function(
    image=image, gpu="T4", timeout=3600, cpu=4, memory=12288,
    secrets=[modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})],
)
def run_audit() -> dict:
    import torch
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from cogitron.data.tokenizer import CogitronTokenizer
    from cogitron.model.seq2seq import CogitronSeq2Seq

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is required")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; audit requires the T4 GPU")
    root = Path(snapshot_download(
        repo_id=MODEL_REPO, repo_type="model",
        allow_patterns=[f"{TOKENIZER_PATH}/*"], token=token,
    ))
    tokenizer = CogitronTokenizer.load(root / TOKENIZER_PATH)
    val_path = hf_hub_download(
        repo_id=DATASET_REPO, repo_type="dataset",
        filename=f"{DATASET_DIR}/validation.jsonl",
        revision=DATASET_REVISION, token=token,
    )
    rows = reservoir_jsonl(val_path, VALIDATION_RESERVOIR_SIZE, SAMPLE_SEED)[:SAMPLE_SIZE]
    checkpoint_path = hf_hub_download(
        repo_id=MODEL_REPO, repo_type="model", filename=CHECKPOINT, token=token,
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if int(checkpoint["pad_token_id"]) != int(tokenizer.pad_token_id):
        raise RuntimeError("Checkpoint/tokenizer PAD mismatch")
    if int(checkpoint["eos_token_id"]) != int(tokenizer.eos_token_id):
        raise RuntimeError("Checkpoint/tokenizer EOS mismatch")
    model = CogitronSeq2Seq(checkpoint["model_cfg"]).cuda().eval()
    model.load_state_dict(checkpoint["model_state"], strict=True)

    modes = ("greedy", "rep_penalty", "no_repeat_bigram", "combined", "top_p_sample")
    results = {}
    for mode_index, mode in enumerate(modes):
        outputs = []
        for i, row in enumerate(rows):
            decoded = decode_one(model, tokenizer, row["prompt"], mode, SAMPLE_SEED + i + mode_index * 1000)
            print(f"AUDIT_PROGRESS mode={mode} sample={i + 1} total={SAMPLE_SIZE}", flush=True)
            outputs.append({
                "prompt": row["prompt"], "reference": row["response"],
                "generated": decoded["text"], "tokens": decoded["tokens"],
                "generated_tokens": decoded["generated_tokens"],
                "termination_reason": decoded["termination_reason"],
                "exact_match_normalized": norm(decoded["text"]) == norm(row["response"]),
            })
        results[mode] = {"metrics": summarize([
            {**x, "generated": x["generated"]} for x in outputs
        ]), "examples": outputs}
    report = {
        "status": "completed", "experiment": "Cogitron V3 decode-only generation audit",
        "checkpoint": CHECKPOINT, "checkpoint_step": int(checkpoint["step"]),
        "validation_revision": DATASET_REVISION, "validation_sample_size": SAMPLE_SIZE,
        "validation_seed": SAMPLE_SEED, "test_split_accessed": False,
        "teacher_forced_validation_metrics": checkpoint.get("metrics", {}),
        "decoding_results": results,
    }
    out = Path("/tmp/cogitron-v3-generation-audit.json")
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    HfApi(token=token).upload_file(
        path_or_fileobj=str(out), path_in_repo=OUTPUT_PATH,
        repo_id=MODEL_REPO, repo_type="model",
        commit_message="Add Cogitron V3 decode-only generation audit",
    )
    print(json.dumps({
        "status": report["status"], "checkpoint_step": report["checkpoint_step"],
        "methods": {k: v["metrics"] for k, v in results.items()},
        "test_split_accessed": False,
    }, indent=2), flush=True)
    return report


@app.local_entrypoint()
def main():
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("Set HF_TOKEN in the local environment")
    result = run_audit.remote()
    print("V3 GENERATION AUDIT UPLOADED", flush=True)
    print(json.dumps({
        "status": result["status"], "checkpoint_step": result["checkpoint_step"],
        "methods": {k: v["metrics"] for k, v in result["decoding_results"].items()},
        "test_split_accessed": False,
    }, indent=2), flush=True)
