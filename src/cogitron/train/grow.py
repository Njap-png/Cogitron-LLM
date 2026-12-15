"""Weight-preserving model growth (net2net-style transplantation).

When the evolve loop widens/deepens Cogitron we do not want to throw away
everything it has learned. This module expands an existing checkpoint into a
larger architecture: old weights are copied into the top-left of every matrix,
new capacity is initialised with small noise, and extra transformer blocks are
seeded from the deepest existing block.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch

# Keys whose second matrix dimension tracks emb_dim.
_EMB_2D = (".att.W_query.weight", ".att.W_key.weight", ".att.W_value.weight", ".att.out_proj.weight")
_EMB_1D = (".att.W_query.bias", ".att.W_key.bias", ".att.W_value.bias", ".att.out_proj.bias")


def _randn(*shape: int, generator: torch.Generator, std: float = 0.02) -> torch.Tensor:
    return (torch.randn(shape, generator=generator, dtype=torch.float32) * std).to(torch.float32)


def _grow_tensor(
    key: str,
    tensor: torch.Tensor,
    emb: int,
    ctx: int,
    vocab: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """Expand a single tensor to the new architecture dimensions."""
    if tensor.dim() == 2:
        rows, cols = tensor.shape
        new_rows, new_cols = rows, cols

        if key in {"tok_emb.weight", "out_head.weight"}:
            # Embedding tables track vocabulary as well as width.
            new_rows, new_cols = max(rows, vocab), emb
        elif key == "pos_emb.weight":
            new_rows, new_cols = ctx, emb
        elif key.endswith(".ff.layers.0.weight"):
            new_rows, new_cols = 4 * emb, emb
        elif key.endswith(".ff.layers.2.weight"):
            new_rows, new_cols = emb, 4 * emb
        elif any(key.endswith(suffix) for suffix in _EMB_2D):
            new_rows, new_cols = emb, emb

        if (new_rows, new_cols) == (rows, cols):
            return tensor

        # Keep old knowledge, initialise the new capacity with tiny noise.
        out = _randn(new_rows, new_cols, generator=generator, std=0.02)
        out[:rows, :cols] = tensor.float()
        return out.to(tensor.dtype)

    if tensor.dim() == 1:
        new_len = tensor.shape[0]
        if any(key.endswith(suffix) for suffix in _EMB_1D):
            new_len = emb
        elif key.endswith(".ff.layers.0.bias"):
            new_len = 4 * emb
        elif key.endswith(".ff.layers.2.bias"):
            new_len = emb
        elif key.endswith(".scale") or key.endswith(".shift"):
            new_len = emb

        if new_len == tensor.shape[0]:
            return tensor

        fill = 1.0 if key.endswith(".scale") else 0.0
        out = torch.full((new_len,), fill, dtype=torch.float32)
        out[: tensor.shape[0]] = tensor.float()
        return out.to(tensor.dtype)

    return tensor


def grow_state_dict(
    state: dict[str, torch.Tensor],
    old_cfg: dict[str, Any],
    new_cfg: dict[str, Any],
    *,
    seed: int = 42,
) -> dict[str, torch.Tensor]:
    """Return a new state dict shaped for ``new_cfg`` with old weights transplanted."""
    old_emb, old_ctx, old_layers = (
        int(old_cfg["emb_dim"]),
        int(old_cfg["context_length"]),
        int(old_cfg["n_layers"]),
    )
    new_emb, new_ctx, new_layers = (
        int(new_cfg["emb_dim"]),
        int(new_cfg["context_length"]),
        int(new_cfg["n_layers"]),
    )
    new_vocab = int(new_cfg["vocab_size"])
    if new_vocab < int(old_cfg["vocab_size"]):
        raise ValueError("grow_state_dict cannot shrink the vocabulary")
    if new_emb < old_emb or new_ctx < old_ctx or new_layers < old_layers:
        raise ValueError("grow_state_dict only supports monotonic growth")

    generator = torch.Generator().manual_seed(int(seed))
    out: dict[str, torch.Tensor] = {}

    for key, tensor in state.items():
        if key.startswith("trf_blocks."):
            parts = key.split(".")
            if len(parts) > 1 and parts[1].isdigit() and int(parts[1]) >= old_layers:
                continue  # drop blocks beyond the target depth
        out[key] = _grow_tensor(key, tensor, new_emb, new_ctx, new_vocab, generator)

    # Seed each brand-new block from the deepest existing block.
    if new_layers > old_layers:
        src_prefix = f"trf_blocks.{old_layers - 1}."
        donors = {k: v for k, v in out.items() if k.startswith(src_prefix)}
        for layer in range(old_layers, new_layers):
            dst_prefix = f"trf_blocks.{layer}."
            for key, tensor in donors.items():
                out[dst_prefix + key[len(src_prefix):]] = tensor.clone()

    return out


def grow_checkpoint(
    src: str | Path,
    dst: str | Path,
    new_model_cfg: dict[str, Any],
    *,
    seed: int = 42,
) -> Path:
    """Transplant an existing checkpoint into a larger architecture."""
    src, dst = Path(src), Path(dst)
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    old_cfg = dict(ckpt["model_cfg"])
    state = grow_state_dict(ckpt["model_state"], old_cfg, new_model_cfg, seed=seed)

    payload: dict[str, Any] = {
        "model_state": state,
        "step": int(ckpt.get("step", 0)),
        "model_cfg": dict(new_model_cfg),
        "extra": {
            "grown_from": str(src),
            "grown_to": str(dst),
            "params": sum(int(t.numel()) for t in state.values()),
        },
    }
    # Optimizer state is intentionally dropped: moments no longer match the shapes.
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, dst)
    total = sum(int(t.numel()) for t in state.values())
    dst.with_suffix(".json").write_text(
        json.dumps(
            {
                "step": payload["step"],
                "model_cfg": payload["model_cfg"],
                "params": {"total": total, "trainable": total},
                "grown_from": str(src),
                "saved": time.time(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return dst
