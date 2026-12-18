"""CPU-only post-hoc diagnosis of the 96K Nano generalization v2 checkpoint.

Evaluates the existing best checkpoint on the same pinned validation reservoir.
It does not train, allocate Modal/GPU compute, or access train/test splits.
Run in Colab after setting HF_TOKEN in Colab Secrets:
    python scripts/diagnose_96k_nano_generalization_v2.py
"""
from __future__ import annotations

import json
import os
import random
import tempfile
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from cogitron.data.seq2seq_pairs import (
    PromptResponseCollator,
    PromptResponseDataset,
    task_family,
)
from cogitron.data.tokenizer import CogitronTokenizer
from cogitron.model.seq2seq import CogitronSeq2Seq
from cogitron.train.seq2seq_supervised import _evaluate

DATASET_REPO = "teddyoas/cogitron-lexical-data"
DATASET_REVISION = "55b9f8e2cc4668cdc0459c06a1fed766276cf034"
DATASET_DIR = "versions/quality-v3/lexical_examples_cc_by_4.0"
MODEL_REPO = "teddyoas/Cogitron-Lexical-v1"
TOKENIZER_PATH = "tokenizers/cogitron-bpe-96k"
CHECKPOINT_PATH = "experiments/96k-nano-generalization-v2/model_weights.pt"
VALIDATION_SAMPLE_SIZE = 1000
VALIDATION_SEED = 20261222
REPORT_PATH = "diagnostics/96k-nano-generalization-v2-posthoc/diagnostic_report.json"


def reservoir_jsonl(path: str, sample_size: int, seed: int) -> tuple[list[dict], int]:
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
            item = {"prompt": prompt, "response": response, "training_eligible": True}
            if len(selected) < sample_size:
                selected.append(item)
            else:
                index = rng.randrange(eligible_seen)
                if index < sample_size:
                    selected[index] = item
    if len(selected) != sample_size:
        raise RuntimeError(f"Expected {sample_size} validation rows; got {len(selected)}")
    return selected, eligible_seen


def normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def main() -> None:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN must be loaded from Colab Secrets")
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    device = torch.device("cpu")
    dtype = torch.float32

    tokenizer_root = Path(snapshot_download(
        repo_id=MODEL_REPO, repo_type="model",
        allow_patterns=[f"{TOKENIZER_PATH}/*"], token=token,
    ))
    tokenizer = CogitronTokenizer.load(tokenizer_root / TOKENIZER_PATH)
    eos_id, pad_id = int(tokenizer.eos_token_id), int(tokenizer.pad_token_id)
    if tokenizer.vocab_size != 96001 or eos_id != 0 or pad_id != 96000:
        raise RuntimeError("The downloaded tokenizer does not match the 96K contract")

    weights_file = hf_hub_download(
        repo_id=MODEL_REPO, repo_type="model", filename=CHECKPOINT_PATH, token=token,
    )
    checkpoint = torch.load(weights_file, map_location="cpu", weights_only=False)
    model = CogitronSeq2Seq(checkpoint["model_cfg"]).to(device).eval()
    model.load_state_dict(checkpoint["model_state"])

    validation_file = hf_hub_download(
        repo_id=DATASET_REPO, repo_type="dataset",
        filename=f"{DATASET_DIR}/validation.jsonl",
        revision=DATASET_REVISION, token=token,
    )
    rows, eligible_seen = reservoir_jsonl(
        validation_file, VALIDATION_SAMPLE_SIZE, VALIDATION_SEED,
    )
    with tempfile.TemporaryDirectory(prefix="cogitron-v2-posthoc-") as temp_dir:
        validation_path = Path(temp_dir) / "validation_1000.jsonl"
        validation_path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\\n" for row in rows),
            encoding="utf-8",
        )
        dataset = PromptResponseDataset(
            str(validation_path), tokenizer,
            max_source_length=model.max_source_length,
            max_target_length=model.max_target_length,
        )
        collator = PromptResponseCollator(
            pad_token_id=pad_id,
            decoder_start_token_id=int(checkpoint["decoder_start_token_id"]),
        )
        loader = DataLoader(dataset, batch_size=8, shuffle=False, collate_fn=collator)
        validation_metrics = _evaluate(model, loader, device, dtype, 0.01, eos_id)

    rows_by_family: dict[str, list[dict]] = {}
    for row in rows:
        rows_by_family.setdefault(task_family(row["prompt"]), []).append(row)
    generation_rows = []
    for index in range(8):
        for family in sorted(rows_by_family):
            if index < len(rows_by_family[family]):
                generation_rows.append(rows_by_family[family][index])
    generation_rows = generation_rows[:32]

    generations = []
    for row in generation_rows:
        source_ids = tokenizer.encode(row["prompt"])[:model.max_source_length]
        source = torch.tensor([source_ids], dtype=torch.long, device=device)
        source_mask = torch.ones_like(source, dtype=torch.bool)
        generated = [int(checkpoint["decoder_start_token_id"])]
        termination = "max_length"
        with torch.inference_mode():
            memory, _ = model.encode(source, source_mask)
            for _ in range(model.max_target_length):
                decoder_ids = torch.tensor([generated], dtype=torch.long, device=device)
                decoder_mask = torch.ones_like(decoder_ids, dtype=torch.bool)
                logits, _ = model.decode(decoder_ids, memory, source_mask, decoder_mask)
                next_id = int(logits[0, -1].argmax().item())
                if next_id == eos_id:
                    termination = "eos"
                    break
                if next_id == pad_id:
                    termination = "pad"
                    break
                generated.append(next_id)
        answer = tokenizer.decode(generated[1:]).strip()
        generations.append({
            "task_family": task_family(row["prompt"]),
            "prompt": row["prompt"],
            "reference": row["response"],
            "generated": answer,
            "generated_tokens": len(generated) - 1,
            "termination_reason": termination,
            "exact_match_normalized": normalize(answer) == normalize(row["response"]),
        })

    exact_matches = sum(item["exact_match_normalized"] for item in generations)
    report = {
        "experiment": "Cogitron 96K Nano generalization v2 post-hoc CPU diagnosis",
        "checkpoint": f"{MODEL_REPO}/{CHECKPOINT_PATH}",
        "dataset_repo": DATASET_REPO,
        "dataset_revision": DATASET_REVISION,
        "validation_split_used": True,
        "validation_sample_size": len(rows),
        "validation_eligible_rows_scanned": eligible_seen,
        "validation_sampling": "uniform reservoir sample, seed=20261222; same as generalization v2",
        "test_split_accessed": False,
        "device": "CPU",
        "gpu_compute_used": False,
        "task_family_counts": dict(Counter(task_family(row["prompt"]) for row in rows)),
        "validation_metrics": validation_metrics,
        "generation_sample_count": len(generations),
        "generation_task_family_counts": dict(Counter(item["task_family"] for item in generations)),
        "generation_termination_counts": dict(Counter(item["termination_reason"] for item in generations)),
        "mean_generated_tokens": sum(item["generated_tokens"] for item in generations) / max(len(generations), 1),
        "generation_exact_matches": exact_matches,
        "generation_exact_match_rate": exact_matches / max(len(generations), 1),
        "unique_generated_answers": len({normalize(item["generated"]) for item in generations}),
        "generations": generations,
    }
    local_report = Path("/tmp/cogitron_96k_nano_v2_posthoc_report.json")
    local_report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\\n", encoding="utf-8")
    HfApi(token=token).upload_file(
        path_or_fileobj=str(local_report),
        path_in_repo=REPORT_PATH,
        repo_id=MODEL_REPO,
        repo_type="model",
        commit_message="Upload CPU-only post-hoc diagnostics for 96K Nano v2",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"POSTHOC_REPORT_UPLOADED: {REPORT_PATH}")


if __name__ == "__main__":
    main()
