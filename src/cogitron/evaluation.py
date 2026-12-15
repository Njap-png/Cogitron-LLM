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
    """Compute token-weighted next-token loss and perplexity."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for batch in batches:
        input_ids, labels = batch["input_ids"], batch["labels"]
        if device is not None:
            input_ids, labels = input_ids.to(device), labels.to(device)
        logits = model(input_ids)
        loss_sum = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            labels.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        total_loss += float(loss_sum.item())
        total_tokens += int((labels != -100).sum().item())
    if total_tokens == 0:
        raise ValueError("Evaluation dataset contains no valid target tokens")
    mean_loss = total_loss / total_tokens
    return {
        "loss": mean_loss,
        "perplexity": math.exp(min(mean_loss, 80.0)),
        "tokens": total_tokens,
    }
