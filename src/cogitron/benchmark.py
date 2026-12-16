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
    if input_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("input_ids must contain integer token IDs")
    model_cfg = getattr(model, "cfg", None)
    if isinstance(model_cfg, dict) and "vocab_size" in model_cfg:
        vocab_size = int(model_cfg["vocab_size"])
        if bool(((input_ids < 0) | (input_ids >= vocab_size)).any()):
            raise ValueError("input_ids contain token IDs outside the model vocabulary")
    device = input_ids.device
    model_context = (
        int(model_cfg["context_length"])
        if isinstance(model_cfg, dict) and "context_length" in model_cfg
        else None
    )
    if context_size is None and model_context is None:
        raise ValueError("context_size is required when the model has no context_length config")
    context = int(context_size if context_size is not None else model_context)
    if context < 1 or (model_context is not None and context > model_context):
        raise ValueError("context_size must be positive and cannot exceed the model context length")
    if input_ids.size(1) > context:
        raise ValueError("prompt length cannot exceed context_size")
    was_training = model.training
    model.eval()

    def synchronize() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    try:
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
    finally:
        model.train(was_training)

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
