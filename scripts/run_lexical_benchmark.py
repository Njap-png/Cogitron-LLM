"""Generate reproducible CPU-only lexical baseline predictions from a Hub model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

DEFAULT_MODEL = "teddyoas/Cogitron-TinyStories-1550"
DEFAULT_REVISION = "6d634da39261746426d1940a771084fb7c524082"


def read_test_rows(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    """Read validated test rows; never silently evaluate train/validation data."""
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}") from exc
            if not isinstance(row, dict):
                raise TypeError(f"Expected an object at {path}:{line_no}")
            if row.get("split") != "test":
                raise ValueError(f"Gold row {line_no} is not from the test split")
            example_id, prompt = row.get("example_id"), row.get("prompt")
            if not isinstance(example_id, str) or not example_id:
                raise TypeError(f"Gold row {line_no} has an invalid example_id")
            if example_id in seen:
                raise ValueError(f"Duplicate test example ID: {example_id}")
            if not isinstance(prompt, str) or not prompt.strip():
                raise TypeError(f"Gold row {line_no} has an invalid prompt")
            seen.add(example_id)
            rows.append(row)
            if limit is not None and len(rows) >= limit:
                break
    if limit is not None and limit < 1:
        raise ValueError("limit must be at least 1")
    if not rows:
        raise ValueError(f"No test examples found in {path}")
    return rows


def generate_prediction(
    prompt: str,
    model: Any,
    tokenizer: Any,
    max_new_tokens: int,
) -> str:
    """Generate one deterministic completion while respecting the model context."""
    import torch

    context_length = getattr(
        model.config,
        "context_length",
        getattr(model.config, "max_position_embeddings", None),
    )
    if not isinstance(context_length, int) or context_length <= max_new_tokens:
        raise ValueError("Model context_length must exceed max_new_tokens")
    prompt_budget = context_length - max_new_tokens
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = encoded["input_ids"][:, -prompt_budget:]
    if input_ids.shape[1] == 0:
        raise ValueError("Tokenized prompt is empty")

    generation_args: dict[str, Any] = {
        "input_ids": input_ids,
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "use_cache": False,
    }
    if tokenizer.eos_token_id is not None:
        generation_args["eos_token_id"] = tokenizer.eos_token_id
        generation_args["pad_token_id"] = tokenizer.eos_token_id

    with torch.inference_mode():
        output_ids = model.generate(**generation_args)
    generated_ids = output_ids[0, input_ids.shape[1] :]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


def run_benchmark(
    gold_path: Path,
    predictions_path: Path,
    model: Any,
    tokenizer: Any,
    limit: int | None = None,
    max_new_tokens: int = 32,
) -> dict[str, int | float | str]:
    """Write one prediction per test example and return coverage metadata."""
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be at least 1")
    rows = read_test_rows(gold_path, limit=limit)
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    with predictions_path.open("w", encoding="utf-8") as stream:
        for row in rows:
            prediction = generate_prediction(
                row["prompt"], model, tokenizer, max_new_tokens
            )
            stream.write(
                json.dumps(
                    {"example_id": row["example_id"], "prediction": prediction},
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )
    return {
        "status": "passed",
        "device": "cpu",
        "gold_examples": len(rows),
        "predictions": len(rows),
        "coverage": 1.0,
        "max_new_tokens": max_new_tokens,
        "predictions_file": str(predictions_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--limit", type=int, default=None, help="Optional smoke-test cap")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, revision=args.revision, trust_remote_code=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        revision=args.revision,
        trust_remote_code=True,
        torch_dtype=torch.float32,
    )
    model.to("cpu")
    model.eval()
    result = run_benchmark(
        args.gold,
        args.predictions,
        model,
        tokenizer,
        limit=args.limit,
        max_new_tokens=args.max_new_tokens,
    )
    result["model"] = args.model
    result["model_revision"] = args.revision
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
