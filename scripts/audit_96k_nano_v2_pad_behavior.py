"""CPU-only audit of PAD-as-decoder-start behavior in the existing 96K Nano V2 checkpoint.

Downloads only the pinned validation split and the existing V2 checkpoint.
It does not train, use Modal/GPU, or access the held-out test split.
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

MODEL_REPO = "teddyoas/Cogitron-Lexical-v1"
DATASET_REPO = "teddyoas/cogitron-lexical-data"
DATASET_REVISION = "55b9f8e2cc4668cdc0459c06a1fed766276cf034"
DATASET_DIR = "versions/quality-v3/lexical_examples_cc_by_4.0"
TOKENIZER_PATH = "tokenizers/cogitron-bpe-96k"
CHECKPOINT_PATH = "experiments/96k-nano-generalization-v2/model_weights.pt"
REPORT_PATH = "diagnostics/96k-nano-generalization-v2-pad-audit/pad_audit.json"
SAMPLE_SIZE = 1000
SEED = 20261222


def reservoir_jsonl(path: str, sample_size: int, seed: int) -> tuple[list[dict], int]:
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
            if len(selected) < sample_size:
                selected.append(item)
            else:
                index = rng.randrange(seen)
                if index < sample_size:
                    selected[index] = item
    if len(selected) != sample_size:
        raise RuntimeError(f"Expected {sample_size} validation rows, found {len(selected)}")
    return selected, seen


def main() -> None:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN must be loaded from Colab Secrets")
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from cogitron.data.seq2seq_pairs import PromptResponseCollator, PromptResponseDataset
    from cogitron.data.tokenizer import CogitronTokenizer
    from cogitron.model.seq2seq import CogitronSeq2Seq

    tokenizer_root = Path(snapshot_download(
        repo_id=MODEL_REPO, repo_type="model",
        allow_patterns=[f"{TOKENIZER_PATH}/*"], token=token,
    ))
    tokenizer = CogitronTokenizer.load(tokenizer_root / TOKENIZER_PATH)
    eos_id, pad_id = int(tokenizer.eos_token_id), int(tokenizer.pad_token_id)
    if tokenizer.vocab_size != 96001 or eos_id != 0 or pad_id != 96000:
        raise RuntimeError(
            f"Unexpected tokenizer contract: vocab={tokenizer.vocab_size}, EOS={eos_id}, PAD={pad_id}"
        )

    checkpoint_file = hf_hub_download(
        repo_id=MODEL_REPO, repo_type="model", filename=CHECKPOINT_PATH, token=token,
    )
    checkpoint = torch.load(checkpoint_file, map_location="cpu", weights_only=False)
    model_cfg = dict(checkpoint["model_cfg"])
    # Explicitly measure the old, unmasked checkpoint behavior.
    model_cfg.pop("pad_token_id", None)
    model = CogitronSeq2Seq(model_cfg).cpu().eval()
    model.load_state_dict(checkpoint["model_state"])

    validation_file = hf_hub_download(
        repo_id=DATASET_REPO, repo_type="dataset",
        filename=f"{DATASET_DIR}/validation.jsonl",
        revision=DATASET_REVISION, token=token,
    )
    rows, eligible_seen = reservoir_jsonl(validation_file, SAMPLE_SIZE, SEED)
    with tempfile.TemporaryDirectory(prefix="cogitron-pad-audit-") as tmp:
        data_path = Path(tmp) / "validation.jsonl"
        data_path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
        dataset = PromptResponseDataset(
            str(data_path), tokenizer,
            max_source_length=model.max_source_length,
            max_target_length=model.max_target_length,
        )
        collator = PromptResponseCollator(
            pad_token_id=pad_id,
            decoder_start_token_id=int(checkpoint["decoder_start_token_id"]),
        )
        loader = DataLoader(dataset, batch_size=8, shuffle=False, collate_fn=collator)

        total = pad_top1 = eos_top1 = correct = 0
        pad_rank_le_10 = 0
        pad_margin_sum = 0.0
        family_counts: Counter[str] = Counter()
        family_pad_top1: Counter[str] = Counter()
        with torch.inference_mode():
            for batch in loader:
                families = batch["task_family"]
                result = model(
                    batch["input_ids"], batch["decoder_input_ids"],
                    batch["attention_mask"], batch["decoder_attention_mask"],
                )
                logits = result["logits"].float()
                labels = batch["labels"]
                valid = labels.ne(-100)
                pred = logits.argmax(-1)
                pad_scores = logits[..., pad_id]
                top_values = logits.topk(10, dim=-1).values
                # Compare tensors at [batch, target_position] granularity.
                # Keeping an extra singleton dimension here would broadcast
                # valid [B, T] against [B, T, 1] incorrectly.
                pad_rank_le_10 += int(((pad_scores >= top_values[..., -1]) & valid).sum())
                pad_top1_mask = pred.eq(pad_id) & valid
                eos_top1_mask = pred.eq(eos_id) & valid
                pad_top1 += int(pad_top1_mask.sum())
                eos_top1 += int(eos_top1_mask.sum())
                correct += int((pred.eq(labels) & valid).sum())
                total += int(valid.sum())
                nonpad_logits = logits.clone()
                nonpad_logits[..., pad_id] = torch.finfo(logits.dtype).min
                pad_margin_sum += float((pad_scores - nonpad_logits.amax(-1))[valid].sum())
                for i, family in enumerate(families):
                    count = int(valid[i].sum())
                    family_counts[family] += count
                    family_pad_top1[family] += int(pad_top1_mask[i].sum())

    report = {
        "experiment": "Cogitron 96K Nano V2 PAD output behavior audit",
        "checkpoint": f"{MODEL_REPO}/{CHECKPOINT_PATH}",
        "dataset_repo": DATASET_REPO,
        "dataset_revision": DATASET_REVISION,
        "validation_split_used": True,
        "validation_sample_size": len(rows),
        "validation_eligible_rows_scanned": eligible_seen,
        "validation_sampling_seed": SEED,
        "test_split_accessed": False,
        "device": "CPU",
        "gpu_compute_used": False,
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "eos_token_id": eos_id,
        "pad_token_id": pad_id,
        "decoder_start_token_id": int(checkpoint["decoder_start_token_id"]),
        "valid_target_tokens": total,
        "pad_top1_count": pad_top1,
        "pad_top1_rate": pad_top1 / max(total, 1),
        "pad_rank_top10_count": pad_rank_le_10,
        "pad_rank_top10_rate": pad_rank_le_10 / max(total, 1),
        "eos_top1_count": eos_top1,
        "eos_top1_rate": eos_top1 / max(total, 1),
        "teacher_forced_token_accuracy": correct / max(total, 1),
        "mean_pad_logit_margin_vs_best_nonpad": pad_margin_sum / max(total, 1),
        "task_family_target_tokens": dict(family_counts),
        "task_family_pad_top1_counts": dict(family_pad_top1),
        "interpretation": (
            "This measures how often PAD wins or ranks highly in the old checkpoint's "
            "teacher-forced output distribution. It is a targeted diagnostic, not proof "
            "that PAD masking alone will fix generation quality."
        ),
    }
    local = Path("/tmp/cogitron_96k_nano_v2_pad_audit.json")
    local.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    HfApi(token=token).upload_file(
        path_or_fileobj=str(local), path_in_repo=REPORT_PATH,
        repo_id=MODEL_REPO, repo_type="model",
        commit_message="Upload CPU-only PAD behavior audit for 96K Nano V2",
    )
    print(json.dumps(report, indent=2))
    print(f"PAD_AUDIT_UPLOADED: {REPORT_PATH}")


if __name__ == "__main__":
    main()
