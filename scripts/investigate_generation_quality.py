"""Investigate prompt handling, EOS behavior, corpus examples, and story continuations.

No training, checkpoint writes, dataset mutation, or Hub publishing occurs.
The report deliberately keeps raw examples and generations for human review.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml
from datasets import load_from_disk

from cogitron.data.tokenizer import CogitronTokenizer
from cogitron.generation_diagnostics import inspect_prompt, select_length_stratified_examples, text_statistics
from cogitron.generate import _load_checkpoint_model, _load_tokenizer
from cogitron.model.gpt import generate_text


DEFAULT_PROMPTS = [
    "Once upon a time, a little fox found a mysterious key.",
    "Lily was afraid of the dark, but one night she heard a tiny voice outside her window.",
    "Tom and his best friend went to the forest to build a treehouse.",
    "A small rabbit wanted to help a bird whose wing was hurt.",
    "Mia lost her favorite red balloon at the park.",
    "When the rain started, Ben invited a lonely puppy into his house.",
    "The little bear did not want to share his toys with anyone.",
    "One morning, a girl discovered that her garden was full of glowing flowers.",
]

SAMPLING = [
    {"name": "conservative", "temperature": 0.7, "top_k": 40, "top_p": 0.9, "repetition_penalty": 1.05},
    {"name": "balanced", "temperature": 0.9, "top_k": 50, "top_p": 0.95, "repetition_penalty": 1.05},
    {"name": "greedy", "temperature": 0.0, "top_k": 0, "top_p": 1.0, "repetition_penalty": 1.0},
]


def load_split(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset split: {path}")
    return list(load_from_disk(str(path)))


def generate_one(model, tokenizer, prompt: str, context: int, setting: dict,
                 *, max_new_tokens: int, min_new_tokens: int, seed: int, device: torch.device) -> dict:
    prompt_info = inspect_prompt(prompt, tokenizer, context)
    prompt_ids = tokenizer.encode(prompt, max_length=context)
    input_ids = torch.tensor([prompt_ids or [tokenizer.eos_token_id or 0]], dtype=torch.long, device=device)
    kwargs = {key: value for key, value in setting.items() if key != "name"}
    output = generate_text(
        model, input_ids.clone(), max_new_tokens, context,
        eos_id=tokenizer.eos_token_id, min_new_tokens=min_new_tokens,
        seed=seed, **kwargs,
    )
    generated_ids = output[0, input_ids.size(1):].tolist()
    eos_position = generated_ids.index(tokenizer.eos_token_id) if tokenizer.eos_token_id in generated_ids else None
    visible_ids = generated_ids[:eos_position] if eos_position is not None else generated_ids
    continuation = tokenizer.decode(visible_ids)
    return {
        "prompt_handling": prompt_info,
        "sampling": setting,
        "seed": seed,
        "generated_token_count_including_eos": len(generated_ids),
        "eos_emitted": eos_position is not None,
        "stop_reason": "eos" if eos_position is not None else "max_new_tokens",
        "continuation": continuation,
        "continuation_statistics": text_statistics(continuation),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/tinystories-t4-context256-repaired.yaml")
    parser.add_argument("--checkpoint", action="append", required=True,
                        help="Repeat as NAME=PATH; provide both original and repaired checkpoints.")
    parser.add_argument("--output", default="reports/generation-quality-investigation/investigation.json")
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--min-new-tokens", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--examples-per-split", type=int, default=12)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.max_new_tokens < 1 or not 0 <= args.min_new_tokens <= args.max_new_tokens:
        parser.error("require max-new-tokens >= 1 and 0 <= min-new-tokens <= max-new-tokens")

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    data_cfg = cfg["data"]
    processed = Path(data_cfg.get("processed_dir", "data/processed"))
    tokenizer_dir = processed / "tokenizer"
    tokenizer = CogitronTokenizer.load(tokenizer_dir)
    context = int(cfg["model"]["context_length"])
    column = data_cfg.get("text_column", "text")
    train_rows = load_split(Path(data_cfg["train_path"]))
    validation_rows = load_split(Path(data_cfg["val_path"]))
    corpus_examples = {
        "train": select_length_stratified_examples(train_rows, tokenizer, text_column=column, count=args.examples_per_split),
        "validation": select_length_stratified_examples(validation_rows, tokenizer, text_column=column, count=args.examples_per_split),
    }

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    report = {
        "purpose": "No-training investigation; heuristic text statistics are not semantic quality scores.",
        "config": args.config,
        "tokenizer": {
            "backend": tokenizer.backend, "vocab_size": tokenizer.vocab_size,
            "eos_token": tokenizer.eos_token, "eos_token_id": tokenizer.eos_token_id,
            "context_length": context,
        },
        "corpus_examples": corpus_examples,
        "checkpoints": {},
        "limitations": [
            "Automatic repetition and punctuation statistics cannot judge narrative coherence or factual sense.",
            "Human review of the included training and validation examples and generated continuations is required.",
            "Only train and validation examples are sampled; test data is intentionally excluded from diagnostic tuning.",
        ],
    }

    for item in args.checkpoint:
        if "=" not in item:
            parser.error(f"checkpoint must use NAME=PATH: {item}")
        name, raw_path = item.split("=", 1)
        if not name or not Path(raw_path).exists():
            raise FileNotFoundError(f"Invalid checkpoint name or missing file: {item}")
        model = _load_checkpoint_model(raw_path, device).eval()
        tok = _load_tokenizer(tokenizer_dir, model)
        checkpoint_report = {
            "path": raw_path, "checkpoint_step": None,
            "prompt_tokenization": {}, "generations": [],
        }
        payload = torch.load(raw_path, map_location="cpu", weights_only=False)
        checkpoint_report["checkpoint_step"] = payload.get("step") if isinstance(payload, dict) else None
        del payload

        for prompt_index, prompt in enumerate(DEFAULT_PROMPTS):
            checkpoint_report["prompt_tokenization"][str(prompt_index + 1)] = inspect_prompt(prompt, tok, context)
            for setting_index, setting in enumerate(SAMPLING):
                generated = generate_one(
                    model, tok, prompt, context, setting,
                    max_new_tokens=args.max_new_tokens, min_new_tokens=args.min_new_tokens,
                    seed=args.seed + prompt_index * 100 + setting_index, device=device,
                )
                checkpoint_report["generations"].append({
                    "prompt_number": prompt_index + 1, "prompt": prompt, **generated,
                })
        report["checkpoints"][name] = checkpoint_report
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "report": str(output), "device": str(device), "context_length": context,
        "prompts": len(DEFAULT_PROMPTS), "sampling_settings": len(SAMPLING),
        "checkpoints": list(report["checkpoints"]),
        "generations_per_checkpoint": len(DEFAULT_PROMPTS) * len(SAMPLING),
        "train_examples": len(corpus_examples["train"]),
        "validation_examples": len(corpus_examples["validation"]),
        "test_split_used": False,
    }, indent=2))


if __name__ == "__main__":
    main()
