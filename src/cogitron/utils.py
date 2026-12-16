from __future__ import annotations

import math
import random
from typing import Any

import numpy as np
import torch

from cogitron.model.params import estimate_parameters  # noqa: F401  (compat re-export)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str = "auto") -> torch.device:
    name = (name or "auto").lower()
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    try:
        device = torch.device(name)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"Unsupported device: {name}") from exc
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA device requested but CUDA is not available")
        if device.index is not None and not 0 <= device.index < torch.cuda.device_count():
            raise ValueError(f"CUDA device index out of range: {device.index}")
    if device.type == "mps" and not (
        getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
    ):
        raise ValueError("MPS device requested but MPS is not available")
    return device


def resolve_dtype(name: str, device: torch.device) -> torch.dtype:
    name = (name or "float32").lower()
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    dtype = mapping.get(name)
    if dtype is None:
        raise ValueError(f"Unsupported dtype: {name}")
    if dtype in (torch.float16, torch.bfloat16) and device.type == "cpu":
        return torch.float32
    return dtype


def count_parameters(model: torch.nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


def get_lr(
    step: int,
    *,
    max_steps: int,
    warmup_steps: int,
    lr: float,
    schedule: str = "cosine",
    min_lr_ratio: float = 0.1,
) -> float:
    """Linear warmup followed by cosine, linear, or constant LR scheduling."""
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError("step must be a non-negative integer")
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1")
    if warmup_steps < 0:
        raise ValueError("warmup_steps must be non-negative")
    if warmup_steps > max_steps:
        raise ValueError("warmup_steps cannot exceed max_steps")
    if not math.isfinite(float(lr)) or lr <= 0:
        raise ValueError("lr must be finite and positive")
    schedule = schedule.lower()
    if schedule not in {"cosine", "linear", "constant"}:
        raise ValueError("lr_schedule must be 'cosine', 'linear', or 'constant'")
    if not 0.0 <= min_lr_ratio <= 1.0:
        raise ValueError("min_lr_ratio must be between 0 and 1")
    if warmup_steps > 0 and step < warmup_steps:
        return lr * float(step + 1) / float(warmup_steps)
    if schedule == "constant":
        return lr
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps - 1)
    progress = min(max(progress, 0.0), 1.0)
    min_lr = min_lr_ratio * lr
    if schedule == "linear":
        return lr - (lr - min_lr) * progress
    return min_lr + 0.5 * (lr - min_lr) * (1.0 + np.cos(np.pi * progress))


def as_dict(obj: Any) -> dict[str, Any]:
    if isinstance(obj, dict):
        return obj
    raise TypeError(f"Expected dict, got {type(obj)}")
