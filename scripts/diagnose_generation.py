"""Run a no-training diagnostic of Cogitron data, tokenizer, objective and sampling.

This script uses only local files already present in the checkout. It never downloads
datasets, changes checkpoints, or starts training.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import torch
import yaml
from datasets import load_from_disk

from cogitron.data.dataset import build_causal_dataset
from cogitron.data.tokenizer import CogitronTokenizer
from cogitron.generation_quality import audit_generation
from cogitron.model.gpt import GPTModel, generate_text


PROMPTS = [
    "Once upon a time, in a small village",
    "The little dog woke up one morning",
    "A curious child found a mysterious box",
    "One sunny day, two friends decided to",
    "A little girl wanted to help her",
]

# A deliberately small, interpretable grid. No single setting is assumed best.
SAMPLING = [
    {"temperature": 0.70, "top_k": 40, "top_p": 0.90, "repetition_penalty": 1.05},
    {"temperature": 0.80, "top_k": 50, "top_p": 0.95, "repetition_penalty": 1.05},
    {"temperature": 0.90, "top_k": 50, "top_p": 0.95, "repetition_penalty": 1.10},
    {"temperature": 1.00, "top_k": 80, "top_p": 0.95, "repetition_penalty": 1.05},
    {"temperature": 0.80, "top_k": 0, "top_p": 0.90, "repetition_penalty": 1.00},
    {"temperature": 0.80, "top_k": 50, "top_p": 1.00, "repetition_penalty": 1.00},
]


def read_texts(path: Path, column: str) -> list[str]:
    ds = load_from_disk(str(path))
    return [str(row[column]).strip() for row in ds if row.get(column) and str(row[column]).strip()]


def audit_data(texts: list[str]) -> dict:
    normalized = [" ".join(t.split()) for t in texts]
    counts = Counter(normalized)
    lengths = [len(t) for t in texts]
    return {
        "documents": len(texts),
        "empty_documents": sum(not t for t in texts),
        "exact_duplicate_documents": sum(n - 1 for n in counts.values() if n > 1),
        "unique_documents": len(counts),
        "characters": sum(lengths),
        "mean_characters": (sum(lengths) / len(lengths)) if lengths else 0,
        "median_characters": sorted(lengths)[len(lengths) // 2] if lengths else 0,
        "min_characters": min(lengths, default=0),
        "max_characters": max(lengths, default=0),
        "short_documents_under_40_chars": sum(n < 40 for n in lengths),
        "documents_with_replacement_character": sum("\ufffd" in t for t in texts),
        "documents_with_tabs": sum("\\t" in t for t in texts),
        "documents_with_trailing_horizontal_whitespace": sum(bool(re.search(r"[ \\t]+$", line)) for t in texts for line in t.splitlines()),
        "documents_with_replacement_character": sum("\\ufffd" in t for t in texts),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/tinystories-t4-longrun.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/tinystories_t4_longrun/best.pt")
    parser.add_argument("--output", default="reports/generation-quality-diagnostics")
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    data_cfg = cfg["data"]
    processed = Path(data_cfg.get("processed_dir", "data/processed"))
    tokenizer_dir = processed / "tokenizer"
    train_path = Path(data_cfg.get("train_path", processed / "train"))
    val_path = Path(data_cfg.get("val_path", processed / "val"))
    test_path = Path(data_cfg.get("test_path", processed / "test"))
    for required in (tokenizer_dir, train_path, val_path, test_path, Path(args.checkpoint)):
        if not required.exists():
            raise FileNotFoundError(f"Required local artifact missing: {required}")

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    tokenizer = CogitronTokenizer.load(tokenizer_dir)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if not isinstance(ckpt, dict) or not isinstance(ckpt.get("model_cfg"), dict):
        raise ValueError("Checkpoint does not contain a valid model_cfg")
    model = GPTModel(ckpt["model_cfg"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    if tokenizer.vocab_size != int(model.cfg["vocab_size"]):
        raise ValueError("Tokenizer/model vocabulary mismatch")

    column = data_cfg.get("text_column", "text")
    train_texts = read_texts(train_path, column)
    val_texts = read_texts(val_path, column)
    test_texts = read_texts(test_path, column)
    data_report = {
        "train": audit_data(train_texts),
        "validation": audit_data(val_texts),
        "test": audit_data(test_texts),
        "split_overlap": {
            "train_validation": len(set(train_texts) & set(val_texts)),
            "train_test": len(set(train_texts) & set(test_texts)),
            "validation_test": len(set(val_texts) & set(test_texts)),
        },
    }

    # Check tokenization stability and document termination behavior.
    roundtrip_samples = (train_texts[:100] + val_texts[:20] + test_texts[:20])
    roundtrip = []
    for text in roundtrip_samples:
        ids = tokenizer.encode(text)
        decoded = tokenizer.decode(ids)
        roundtrip.append({"tokens": len(ids), "exact_roundtrip": decoded == text})
    tokenizer_report = {
        "backend": tokenizer.backend,
        "vocab_size": tokenizer.vocab_size,
        "eos_token": tokenizer.eos_token,
        "eos_token_id": tokenizer.eos_token_id,
        "roundtrip_sample_count": len(roundtrip),
        "roundtrip_exact_count": sum(x["exact_roundtrip"] for x in roundtrip),
        "roundtrip_failure_examples": [i for i, x in enumerate(roundtrip) if not x["exact_roundtrip"]][:10],
    }

    # Inspect real causal windows and independently verify next-token alignment.
    train_ds = build_causal_dataset(train_path, tokenizer, int(model.cfg["context_length"]), text_column=column)
    if not len(train_ds):
        raise RuntimeError("Training dataset produced no causal windows")
    example = train_ds[0]
    valid = example["labels"] != -100
    objective_report = {
        "objective": "causal next-token cross entropy",
        "context_length": int(model.cfg["context_length"]),
        "training_windows": len(train_ds),
        "first_window_valid_targets": int(valid.sum()),
        "first_window_alignment_pass": bool(torch.equal(
            example["input_ids"][1:][valid[1:]], example["labels"][:-1][valid[1:]]
        )),
        "padding_targets_ignored": bool((example["labels"][~valid] == -100).all()),
        "eos_token_id": tokenizer.eos_token_id,
        "note": "Each source document is tokenized separately and terminated with EOS before windows are formed.",
    }

    results = []
    for prompt_index, prompt in enumerate(PROMPTS):
        prompt_ids = tokenizer.encode(prompt, max_length=int(model.cfg["context_length"]))
        input_ids = torch.tensor([prompt_ids or [tokenizer.eos_token_id or 0]], dtype=torch.long, device=device)
        for setting_index, setting in enumerate(SAMPLING):
            torch.manual_seed(args.seed + prompt_index * 100 + setting_index)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(args.seed + prompt_index * 100 + setting_index)
            output = generate_text(
                model, input_ids.clone(), args.max_new_tokens,
                int(model.cfg["context_length"]),
                eos_id=tokenizer.eos_token_id,
                min_new_tokens=12,
                seed=args.seed + prompt_index * 100 + setting_index,
                **setting,
            )
            continuation = tokenizer.decode(output[0, input_ids.size(1):].tolist())
            quality = audit_generation(prompt, continuation)
            results.append({
                "prompt": prompt,
                "sampling": setting,
                "continuation": continuation,
                "quality_audit": quality,
            })

    # Aggregate by sampling config: heuristic warning rate is only a triage metric.
    aggregate = []
    for setting in SAMPLING:
        group = [r for r in results if r["sampling"] == setting]
        aggregate.append({
            "sampling": setting,
            "warning_count": sum(r["quality_audit"]["status"] != "pass" for r in group),
            "mean_ngram_repetition_ratio": sum(r["quality_audit"]["ngram_repetition_ratio"] for r in group) / len(group),
            "mean_word_count": sum(r["quality_audit"]["word_count"] for r in group) / len(group),
        })

    report = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": ckpt.get("step"),
        "device": str(device),
        "data": data_report,
        "tokenizer": tokenizer_report,
        "training_objective": objective_report,
        "sampling_sweep": {"settings": aggregate, "samples": results},
        "interpretation": [
            "Sampling heuristics are not a semantic quality metric; inspect the saved continuations.",
            "The 128-token context is a likely capacity bottleneck for multi-sentence story coherence.",
            "A larger context or changed objective requires a controlled new training run and fresh evaluation; this script does not modify weights.",
        ],
    }
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "diagnostics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(out / "diagnostics.json"),
        "checkpoint_step": report["checkpoint_step"],
        "context_length": objective_report["context_length"],
        "tokenizer_roundtrip": f"{tokenizer_report['roundtrip_exact_count']}/{tokenizer_report['roundtrip_sample_count']}",
        "split_overlap": data_report["split_overlap"],
        "sampling_settings": len(aggregate),
        "generated_samples": len(results),
    }, indent=2))


if __name__ == "__main__":
    main()
