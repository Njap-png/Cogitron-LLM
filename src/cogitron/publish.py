"""Publish checkpoints and a generated model card to the Hugging Face Hub."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

CODE_URL = "https://github.com/Njap-png/Cogitron-LLM"


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _read_latest_metric(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    latest: dict[str, Any] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            latest = json.loads(line)
        except json.JSONDecodeError:
            continue
    return latest


def build_model_card(
    sidecar: dict[str, Any],
    metric: dict[str, Any] | None = None,
    repo_id: str | None = None,
) -> str:
    """Render a Hugging Face model card from checkpoint metadata."""
    metric = metric or {}
    model = sidecar.get("model_cfg") or {}
    params = (sidecar.get("params") or {}).get("total")
    step = sidecar.get("step", "?")
    val_loss = metric.get("val_loss")
    train_loss = metric.get("train_loss")

    arch = " · ".join(
        part
        for part in (
            f"{model.get('n_layers', '?')} layers",
            f"{model.get('emb_dim', '?')} dim",
            f"{model.get('n_heads', '?')} heads",
            f"context {model.get('context_length', '?')}",
        )
        if part
    )
    params_text = f"{params:,}" if isinstance(params, int) else "?"
    val_text = f"{val_loss:.6f}" if isinstance(val_loss, (int, float)) else "—"
    train_text = f"{train_loss:.6f}" if isinstance(train_loss, (int, float)) else "—"
    repo_line = f"\nModel repo: https://huggingface.co/{repo_id}" if repo_id else ""

    return f"""---
library_name: pytorch
tags:
- cogitron
- gpt
- from-scratch
- language-model
---

# Cogitron

Cogitron is a GPT-style language model trained from scratch with
[Cogitron]({CODE_URL}): ingest → pretraining → RSI → autonomous architecture growth.{repo_line}

## Checkpoint

| | |
|---|---|
| Step | {step} |
| Parameters | {params_text} |
| Architecture | {arch} |
| Validation loss | {val_text} |
| Train loss | {train_text} |

## Files

- `latest.pt` — PyTorch checkpoint (`model_state`, `model_cfg`, `step`)
- `latest.json` — checkpoint metadata (step, parameters, shape)
- `latest.yaml` — training config used for the run
- `metrics.jsonl` — evaluation history
- `tokenizer/` — tokenizer files (when present)

## Load it

```python
import torch
from cogitron.model.gpt import GPTModel

ckpt = torch.load("latest.pt", map_location="cpu", weights_only=False)
model = GPTModel(ckpt["model_cfg"])
model.load_state_dict(ckpt["model_state"])
```

Clone the code: {CODE_URL}
"""


def publish_checkpoint(
    checkpoint: str | Path,
    repo_id: str,
    *,
    private: bool = False,
    message: str | None = None,
    tokenizer_dir: str | Path | None = None,
    token: str | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Upload a checkpoint, sidecars, tokenizer and model card in one HF commit."""
    from huggingface_hub import CommitOperationAdd, HfApi

    ckpt = Path(checkpoint)
    if not ckpt.exists():
        raise FileNotFoundError(f"checkpoint not found: {ckpt}")
    if "/" not in repo_id:
        raise ValueError("repo must look like 'user/Cogitron-LLM'")

    sidecar_path = ckpt.with_suffix(".json")
    config_path = ckpt.with_suffix(".yaml")
    metrics_path = ckpt.parent / "metrics.jsonl"
    sidecar = _read_json(sidecar_path)
    metric = _read_latest_metric(metrics_path)
    step = sidecar.get("step", "latest")
    commit_message = message or f"Publish checkpoint step {step}"

    operations = [CommitOperationAdd(path_in_repo=ckpt.name, path_or_fileobj=str(ckpt))]
    for path in (sidecar_path, config_path, metrics_path):
        if path.exists():
            operations.append(CommitOperationAdd(path_in_repo=path.name, path_or_fileobj=str(path)))

    tokenizer = Path(tokenizer_dir) if tokenizer_dir else None
    if tokenizer and tokenizer.is_dir():
        for file in sorted(tokenizer.iterdir()):
            if file.is_file():
                operations.append(
                    CommitOperationAdd(path_in_repo=f"tokenizer/{file.name}", path_or_fileobj=str(file))
                )

    card = build_model_card(sidecar, metric, repo_id)
    operations.append(
        CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card.encode("utf-8"))
    )

    if log:
        log(f"publishing {ckpt} -> {repo_id}")
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    commit = api.create_commit(
        repo_id=repo_id,
        repo_type="model",
        operations=operations,
        commit_message=commit_message,
    )

    if log:
        log(f"published {len(operations)} files · commit {commit.oid[:7]}")
    return {
        "repo_id": repo_id,
        "url": f"https://huggingface.co/{repo_id}",
        "commit": commit.oid,
        "files": [op.path_in_repo for op in operations],
        "step": step,
    }
