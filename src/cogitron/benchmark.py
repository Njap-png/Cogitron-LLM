"""Small, reproducible inference benchmark helpers."""

from __future__ import annotations

import time
from typing import Any

import torch

from cogitron.model.gpt import GPTModel, generate_text


@torch.no_grad()
def benchmark_generation(
    model: GPTModel,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int = 64,
    context_size: int | None = None,
    warmup: int = 2,
    repeats: int = 3,
) -> dict[str, Any]:
    """Measure average generation latency, generated tokens/sec, and peak memory."""
    if input_ids.ndim != 2 or input_ids.size(0) < 1 or input_ids.size(1) < 1:
        raise ValueError("input_ids must be a non-empty 2D tensor")
    if max_new_tokens < 1 or warmup < 0 or repeats < 1:
        raise ValueError("max_new_tokens and repeats must be positive; warmup cannot be negative")
    device = input_ids.device
    context = int(context_size or model.cfg["context_length"])
    model.eval()

    def synchronize() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for _ in range(warmup):
        generate_text(model, input_ids, max_new_tokens, context, temperature=0, top_k=None)
    synchronize()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    durations = []
    output_tokens = 0
    for _ in range(repeats):
        synchronize()
        started = time.perf_counter()
        output = generate_text(model, input_ids, max_new_tokens, context, temperature=0, top_k=None)
        synchronize()
        durations.append(time.perf_counter() - started)
        output_tokens = int((output.size(1) - input_ids.size(1)) * input_ids.size(0))

    avg_seconds = sum(durations) / len(durations)
    result: dict[str, Any] = {
        "device": str(device),
        "batch_size": int(input_ids.size(0)),
        "prompt_tokens": int(input_ids.size(1)),
        "generated_tokens": output_tokens,
        "max_new_tokens": int(max_new_tokens),
        "warmup_runs": int(warmup),
        "repeats": int(repeats),
        "latency_seconds": avg_seconds,
        "tokens_per_second": output_tokens / max(avg_seconds, 1e-12),
    }
    if device.type == "cuda":
        result["peak_memory_bytes"] = int(torch.cuda.max_memory_allocated(device))
        result["peak_memory_mb"] = result["peak_memory_bytes"] / (1024 * 1024)
    else:
        result["peak_memory_bytes"] = None
        result["peak_memory_mb"] = None
    return result
