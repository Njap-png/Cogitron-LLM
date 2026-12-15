"""Fast, dependency-free parameter estimates for the GPT architecture."""

from __future__ import annotations

from typing import Any


def estimate_parameters(model_cfg: dict[str, Any]) -> dict[str, int]:
    """Analytically count GPTModel parameters without allocating a model.

    Mirrors ``model/gpt.py`` exactly: embedding tables, transformer blocks
    (4 attention projections + 2-layer MLP + 2 LayerNorms) and the output head.
    """
    vocab = int(model_cfg["vocab_size"])
    emb = int(model_cfg["emb_dim"])
    ctx = int(model_cfg["context_length"])
    layers = int(model_cfg["n_layers"])
    qkv_bias = bool(model_cfg.get("qkv_bias", False))

    tok_emb = vocab * emb
    pos_emb = ctx * emb
    # W_query/W_key/W_value (emb x emb each) + out_proj (emb x emb + bias)
    attn = 4 * emb * emb + (4 * emb if qkv_bias else emb)
    # Linear(emb, 4*emb) + Linear(4*emb, emb), both with bias
    ff = 8 * emb * emb + 5 * emb
    norms = 4 * emb  # two LayerNorms per block
    block = attn + ff + norms
    final_norm = 2 * emb
    out_head = emb * vocab

    total = tok_emb + pos_emb + layers * block + final_norm + out_head
    return {"total": total, "trainable": total}


def estimate_resource_requirements(model_cfg: dict[str, Any], *, dtype_bytes: int = 4) -> dict[str, int | float]:
    """Estimate parameter and optimizer memory; excludes activations and runtime overhead."""
    if dtype_bytes not in {2, 4, 8}:
        raise ValueError("dtype_bytes must be one of 2, 4, or 8")
    parameters = estimate_parameters(model_cfg)["total"]
    parameter_bytes = parameters * dtype_bytes
    # Adam commonly keeps two FP32 moments; include FP32 master weights for low precision.
    optimizer_bytes = parameters * (8 + (4 if dtype_bytes < 4 else 0))
    return {
        "parameters": parameters,
        "parameter_bytes": parameter_bytes,
        "parameter_gib": parameter_bytes / (1024 ** 3),
        "adam_optimizer_bytes_estimate": optimizer_bytes,
        "training_state_bytes_estimate": parameter_bytes + optimizer_bytes + parameters * 4,
        "dtype_bytes": dtype_bytes,
        "note": "Estimates exclude activations, gradients communication buffers, allocator fragmentation, and framework overhead.",
    }
