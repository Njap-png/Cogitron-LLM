from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn.functional as F


@torch.no_grad()
def evaluate_perplexity(
    model: torch.nn.Module,
    batches: Iterable[dict[str, torch.Tensor]],
    *,
    device: torch.device | str | None = None,
) -> dict[str, float | int]:
    """Compute token-weighted next-token loss, accuracy, and perplexity.

    The model's prior train/eval mode is restored even if evaluation raises.
    """
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    correct_tokens = 0
    try:
        for batch in batches:
            if "input_ids" not in batch or "labels" not in batch:
                raise ValueError("Each evaluation batch must contain input_ids and labels")
            input_ids, labels = batch["input_ids"], batch["labels"]
            if input_ids.ndim != 2 or labels.shape != input_ids.shape:
                raise ValueError("input_ids and labels must have the same 2D shape")
            if device is not None:
                input_ids, labels = input_ids.to(device), labels.to(device)
            logits = model(input_ids)
            if logits.ndim != 3 or logits.shape[:2] != labels.shape:
                raise ValueError("Model logits must have shape [batch, sequence, vocabulary]")
            flat_labels = labels.reshape(-1)
            valid = flat_labels != -100
            if not bool(valid.any()):
                continue
            flat_logits = logits.reshape(-1, logits.size(-1))
            loss_sum = F.cross_entropy(flat_logits, flat_labels, ignore_index=-100, reduction="sum")
            total_loss += float(loss_sum.item())
            total_tokens += int(valid.sum().item())
            correct_tokens += int((flat_logits.argmax(dim=-1)[valid] == flat_labels[valid]).sum().item())
    finally:
        model.train(was_training)
    if total_tokens == 0:
        raise ValueError("Evaluation dataset contains no valid target tokens")
    mean_loss = total_loss / total_tokens
    return {
        "loss": mean_loss,
        "perplexity": math.exp(min(mean_loss, 80.0)),
        "accuracy": correct_tokens / total_tokens,
        "correct_tokens": correct_tokens,
        "tokens": total_tokens,
    }

def compare_evaluation_results(results: dict[str, dict[str, float | int]], *,
                               baseline: str | None = None) -> dict[str, dict[str, float | int | bool | str]]:
    """Compare checkpoint reports against a baseline; negative deltas improve."""
    if not results:
        raise ValueError("At least one evaluation result is required")
    baseline_name = baseline or next(iter(results))
    if baseline_name not in results:
        raise ValueError(f"Unknown baseline checkpoint: {baseline_name}")
    base_loss = float(results[baseline_name]["loss"])
    base_ppl = float(results[baseline_name]["perplexity"])
    if base_loss < 0 or base_ppl <= 0:
        raise ValueError("Evaluation loss must be non-negative and perplexity positive")
    compared = {}
    for name, result in results.items():
        loss, perplexity = float(result["loss"]), float(result["perplexity"])
        if loss < 0 or perplexity <= 0:
            raise ValueError(f"Invalid evaluation metrics for {name}")
        compared[name] = {"loss": loss, "perplexity": perplexity,
            "tokens": int(result.get("tokens", 0)), "loss_delta": loss - base_loss,
            "perplexity_delta": perplexity - base_ppl, "improved": loss < base_loss,
            "baseline": baseline_name}
    return compared
