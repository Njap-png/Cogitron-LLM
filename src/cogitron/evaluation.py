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
    top5_correct_tokens = 0
    try:
        model_cfg = getattr(model, "cfg", None)
        vocab_size = None
        if isinstance(model_cfg, dict) and "vocab_size" in model_cfg:
            raw_vocab_size = model_cfg["vocab_size"]
            if isinstance(raw_vocab_size, bool) or not isinstance(raw_vocab_size, int) or raw_vocab_size < 1:
                raise ValueError("model cfg vocab_size must be a positive integer")
            vocab_size = raw_vocab_size
        for batch in batches:
            if "input_ids" not in batch or "labels" not in batch:
                raise ValueError("Each evaluation batch must contain input_ids and labels")
            input_ids, labels = batch["input_ids"], batch["labels"]
            if input_ids.ndim != 2 or labels.shape != input_ids.shape:
                raise ValueError("input_ids and labels must have the same 2D shape")
            if input_ids.dtype not in (torch.int32, torch.int64):
                raise ValueError("input_ids must contain integer token IDs")
            if labels.dtype not in (torch.int32, torch.int64):
                raise ValueError("labels must contain integer token IDs")
            if vocab_size is not None:
                if bool(((input_ids < 0) | (input_ids >= vocab_size)).any()):
                    raise ValueError("input_ids contain token IDs outside the model vocabulary")
            if device is not None:
                input_ids, labels = input_ids.to(device), labels.to(device)
            logits = model(input_ids)
            if logits.ndim != 3 or logits.shape[:2] != labels.shape or logits.size(-1) < 1:
                raise ValueError("Model logits must have shape [batch, sequence, vocabulary]")
            if vocab_size is not None and logits.size(-1) != vocab_size:
                raise ValueError("Model logits vocabulary size does not match model cfg")
            if not bool(torch.isfinite(logits).all()):
                raise ValueError("Model logits contain non-finite values")
            # Cross entropy requires int64 class indices even though int32
            # token tensors are accepted at the input boundary.
            flat_labels = labels.reshape(-1).to(dtype=torch.long)
            valid_labels = flat_labels[flat_labels != -100]
            if valid_labels.numel() and bool(((valid_labels < 0) | (valid_labels >= logits.size(-1))).any()):
                raise ValueError("labels contain token IDs outside the model vocabulary")
            valid = flat_labels != -100
            if not bool(valid.any()):
                continue
            flat_logits = logits.reshape(-1, logits.size(-1))
            loss_sum = F.cross_entropy(flat_logits, flat_labels, ignore_index=-100, reduction="sum")
            total_loss += float(loss_sum.item())
            total_tokens += int(valid.sum().item())
            valid_logits, valid_labels = flat_logits[valid], flat_labels[valid]
            correct_tokens += int((valid_logits.argmax(dim=-1) == valid_labels).sum().item())
            top_k = min(5, valid_logits.size(-1))
            top5_correct_tokens += int((valid_logits.topk(top_k, dim=-1).indices == valid_labels.unsqueeze(-1)).any(dim=-1).sum().item())
    finally:
        model.train(was_training)
    if total_tokens == 0:
        raise ValueError("Evaluation dataset contains no valid target tokens")
    mean_loss = total_loss / total_tokens
    return {
        "loss": mean_loss,
        "perplexity": math.exp(min(mean_loss, 80.0)),
        "accuracy": correct_tokens / total_tokens,
        "top5_accuracy": top5_correct_tokens / total_tokens,
        "top5_correct_tokens": top5_correct_tokens,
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
    def validated_metrics(name: str, result: dict[str, float | int]) -> tuple[float, float, int]:
        try:
            loss, perplexity = float(result["loss"]), float(result["perplexity"])
            raw_tokens = result.get("tokens", 0)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Missing or invalid evaluation metrics for {name}") from exc
        if not math.isfinite(loss) or loss < 0 or not math.isfinite(perplexity) or perplexity <= 0:
            raise ValueError(f"Invalid evaluation metrics for {name}: loss/perplexity must be finite and in range")
        if isinstance(raw_tokens, bool) or not isinstance(raw_tokens, int):
            raise ValueError(f"Invalid token count for {name}: expected a positive integer")
        tokens = raw_tokens
        if tokens <= 0:
            raise ValueError(f"Invalid token count for {name}: evaluation must cover at least one token")
        return loss, perplexity, tokens

    base_loss, base_ppl, _ = validated_metrics(baseline_name, results[baseline_name])
    compared = {}
    for name, result in results.items():
        loss, perplexity, tokens = validated_metrics(name, result)
        compared[name] = {"loss": loss, "perplexity": perplexity,
            "tokens": tokens, "loss_delta": loss - base_loss,
            "perplexity_delta": perplexity - base_ppl, "improved": loss < base_loss,
            "baseline": baseline_name}
    return compared

 
def summarize_generalization(train, validation, test=None, *, max_loss_gap: float = 0.5) -> dict[str, object]:
    """Report train-to-held-out loss gaps as diagnostic signals."""
    if (
        isinstance(max_loss_gap, bool)
        or not isinstance(max_loss_gap, (int, float))
        or not math.isfinite(max_loss_gap)
        or max_loss_gap < 0
    ):
        raise ValueError("max_loss_gap must be finite and non-negative")
    datasets = {"train": train, "validation": validation}
    if test is not None:
        datasets["test"] = test
    for name, metrics in datasets.items():
        try:
            loss = float(metrics["loss"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{name} metrics must include a numeric loss") from exc
        if not math.isfinite(loss) or loss < 0:
            raise ValueError(f"{name} loss must be finite and non-negative")
    train_loss = float(train["loss"])
    gaps = {name: float(metrics["loss"]) - train_loss for name, metrics in datasets.items() if name != "train"}
    flagged = [name for name, gap in gaps.items() if gap > max_loss_gap]
    return {
        "losses": {name: float(metrics["loss"]) for name, metrics in datasets.items()},
        "loss_gaps_vs_train": gaps,
        "max_loss_gap": max_loss_gap,
        "status": "warn" if flagged else "pass",
        "warnings": [f"{name}_generalization_gap" for name in flagged],
        "note": "Loss gaps are diagnostic; compare representative, leakage-free splits.",
    }
