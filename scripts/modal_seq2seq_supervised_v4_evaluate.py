"""Held-out supervised response evaluation and Hugging Face publication."""
from __future__ import annotations

import json
import os
from pathlib import Path

import modal

APP_NAME = "cogitron-seq2seq-supervised-v4-evaluation"
VOLUME_NAME = "cogitron-seq2seq-checkpoints"
DATASET_REPO = "teddyoas/cogitron-lexical-data"
DATASET_REVISION = "55b9f8e2cc4668cdc0459c06a1fed766276cf034"
DATASET_DIR = "versions/quality-v3/lexical_examples_cc_by_4.0"
MODEL_REPO = "teddyoas/Cogitron-Lexical-v1"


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
def evaluate_trial() -> dict:
    import torch
    import torch.nn.functional as F
    from huggingface_hub import HfApi, hf_hub_download
    from torch.utils.data import DataLoader

    from cogitron.data.seq2seq_pairs import (
        PromptResponseCollator,
        PromptResponseDataset,
    )
    from cogitron.data.tokenizer import CogitronTokenizer
    from cogitron.model.seq2seq import CogitronSeq2Seq

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN missing")
    model_dir = Path("/checkpoints/seq2seq_supervised_v4")
    checkpoints.reload()
    ckpt_path = model_dir / "latest.pt"
    if not ckpt_path.exists():
        raise RuntimeError(f"Missing trained checkpoint: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    tokenizer = CogitronTokenizer.load(model_dir / "tokenizer")
    model = CogitronSeq2Seq(checkpoint["model_cfg"])
    model.load_state_dict(checkpoint["model_state"])
    device = torch.device("cuda")
    model.to(device).eval()
    test_source = hf_hub_download(repo_id=DATASET_REPO, repo_type="dataset",
        filename=f"{DATASET_DIR}/test.jsonl", revision=DATASET_REVISION, token=token)
    eval_path = Path("/tmp/cogitron-supervised-test.jsonl")
    eligible = _write_random_eligible_subset(
        test_source, eval_path, limit=2000, seed=20261222
    )
    dataset = PromptResponseDataset(str(eval_path), tokenizer,
        max_source_length=model.max_source_length, max_target_length=model.max_target_length)
    collator = PromptResponseCollator(pad_token_id=checkpoint["pad_token_id"],
        decoder_start_token_id=checkpoint["decoder_start_token_id"])
    loader = DataLoader(dataset, batch_size=8, shuffle=False, collate_fn=collator)
    total_loss = correct = count = 0
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(batch["input_ids"], batch["decoder_input_ids"],
                batch["attention_mask"], batch["decoder_attention_mask"])["logits"]
            labels = batch["labels"]
            loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=-100, reduction="sum")
            valid = labels.ne(-100)
            total_loss += loss.item()
            correct += (logits.argmax(-1).eq(labels) & valid).sum().item()
            count += valid.sum().item()

    with eval_path.open(encoding="utf-8") as handle:
        sample_rows = [json.loads(line) for line in handle]
    import random
    sample_rows = random.Random(20261223).sample(sample_rows, k=min(8, len(sample_rows)))
    generations = []
    for row in sample_rows[:8]:
        source = tokenizer.encode(row["prompt"])[:model.max_source_length]
        source_tensor = torch.tensor([source], dtype=torch.long, device=device)
        source_mask = torch.ones_like(source_tensor, dtype=torch.bool)
        memory, _ = model.encode(source_tensor, source_mask)
        generated = [int(checkpoint["decoder_start_token_id"])]
        for _ in range(model.max_target_length):
            dec = torch.tensor([generated], dtype=torch.long, device=device)
            dec_mask = torch.ones_like(dec, dtype=torch.bool)
            logits, _ = model.decode(dec, memory, source_mask, dec_mask)
            next_id = int(logits[0, -1].argmax().item())
            if next_id in (checkpoint["eos_token_id"], checkpoint["pad_token_id"]):
                break
            generated.append(next_id)
        answer = tokenizer.decode(generated[1:])
        generations.append({"prompt": row["prompt"], "reference": row["response"], "generated": answer})
    unique_answers = len({item["generated"].strip() for item in generations})
    report = {
        "experiment": "supervised prompt-to-response encoder-decoder v4",
        "dataset_revision": DATASET_REVISION,
        "test_reservoir_seed": 20261222,
        "prefix_preserving_truncation": True,
        "checkpoint_microbatches": checkpoint["step"],
        "optimizer_updates": checkpoint["step"] // 2,
        "tokens_seen": checkpoint["tokens_seen"],
        "gpu": torch.cuda.get_device_name(0),
        "test_reservoir_examples": eligible,
        "heldout_examples": len(dataset),
        "heldout_response_tokens": count,
        "response_loss": total_loss / max(count, 1),
        "response_token_accuracy": correct / max(count, 1),
        "generation_sample_count": len(generations),
        "unique_generated_answers": unique_answers,
        "generations": generations,
        "note": "Automatic token metrics do not establish semantic answer quality; inspect generated examples.",
    }
    (model_dir / "heldout_evaluation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    (model_dir / "README.md").write_text(
        "---\npipeline_tag: text2text-generation\ntags:\n- encoder-decoder\n- experimental\n- cogitron\n---\n\n# Cogitron supervised encoder-decoder v4\n\n"
        "Small T4 experiment trained on prompt-to-response pairs. "
        "The encoder receives the prompt; the decoder predicts the response plus EOS. "
        "This is an experimental checkpoint, not a production-ready model.\n"
    )
    api = HfApi(token=token)
    api.create_repo(repo_id=MODEL_REPO, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(repo_id=MODEL_REPO, repo_type="model", folder_path=str(model_dir),
        path_in_repo="seq2seq-supervised-v4", commit_message="Upload supervised Cogitron v4 evaluation")
    return report


@app.local_entrypoint()
def main():
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("Set HF_TOKEN from Colab Secrets before running")
    print(json.dumps(evaluate_trial.remote(), indent=2))
