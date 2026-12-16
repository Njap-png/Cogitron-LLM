"""Publish checkpoints and a generated model card to the Hugging Face Hub."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

CODE_URL = "https://github.com/Njap-png/Cogitron-LLM"


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _read_latest_metric(path: Path) -> dict[str, Any]:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return {}
    latest: dict[str, Any] = {}
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            latest = value
    return latest


def _validate_repo_id(repo_id: str) -> str:
    """Reject malformed Hub repo IDs before exporting or touching the network."""
    if not isinstance(repo_id, str):
        raise TypeError("repo_id must be a string")
    parts = repo_id.split("/")
    component = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}")
    if (
        len(parts) != 2
        or any(
            not component.fullmatch(part)
            or part.endswith((".", "-"))
            or "--" in part
            or ".." in part
            or part.endswith(".git")
            for part in parts
        )
    ):
        raise ValueError("repo must look like 'user/Cogitron-LLM'")
    return repo_id


def _dataset_frontmatter(dataset: str | None) -> str:
    if not dataset:
        return ""
    value = dataset.removeprefix("hf://").strip()
    try:
        _validate_repo_id(value)
    except (TypeError, ValueError):
        return ""
    return f"datasets:\n- {value}\n"


def build_model_card(
    sidecar: dict[str, Any],
    metric: dict[str, Any] | None = None,
    repo_id: str | None = None,
    dataset: str | None = None,
) -> str:
    """Render a Hugging Face model card from checkpoint metadata."""
    sidecar = sidecar if isinstance(sidecar, dict) else {}
    metric = metric if isinstance(metric, dict) else {}
    model = sidecar.get("model_cfg")
    model = model if isinstance(model, dict) else {}
    params_meta = sidecar.get("params")
    params = params_meta.get("total") if isinstance(params_meta, dict) else None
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
    dataset_text = (
        str(dataset).replace("\\", "\\\\").replace("|", "\\|")
        .replace("`", "\\`").replace("\r", " ").replace("\n", " ")
        if dataset else "the training corpus configured for this checkpoint"
    )
    dataset_meta = _dataset_frontmatter(dataset)
    load_repo = repo_id or "user/Cogitron-LLM"

    return f"""---
library_name: transformers
pipeline_tag: text-generation
tags:
- cogitron
- gpt
- from-scratch
- language-model
{dataset_meta}---

# Cogitron

Cogitron is a GPT-style language model trained from scratch with
[Cogitron]({CODE_URL}): ingest → pretraining → RSI → autonomous architecture growth.{repo_line}

This is a research checkpoint, not a general-purpose assistant. It is small
({params_text} parameters) and should be evaluated on the data it was trained on.

## Checkpoint

| | |
|---|---|
| Step | {step} |
| Parameters | {params_text} |
| Architecture | {arch} |
| Validation loss | {val_text} |
| Train loss | {train_text} |
| Training data | {dataset_text} |

## Files

- `model.safetensors` — weights in standard Transformers format
- `config.json`, `configuration_cogitron.py`, `modeling_cogitron.py` — model config + remote code
- `generation_config.json` — default generation settings
- `tokenizer.json`, `tokenizer_config.json`, `cogitron_tokenizer.json` — tokenizer at the repo root
- `latest.pt` — native PyTorch checkpoint (`model_state`, `optimizer_state`, `model_cfg`, `step`)
- `latest.json`, `latest.yaml`, `metrics.jsonl` — checkpoint metadata and training history

## Use with Transformers

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "{load_repo}"
tokenizer = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=True)

inputs = tokenizer("Once upon a time", return_tensors="pt")
output = model.generate(
    **inputs,
    max_new_tokens=80,
    do_sample=True,
    top_k=50,
    temperature=0.9,
)
print(tokenizer.decode(output[0], skip_special_tokens=True))
```

## Use with native Cogitron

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
    dataset: str | None = None,
    token: str | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Export, then upload a checkpoint and model card in one HF commit."""
    from huggingface_hub import CommitOperationAdd, HfApi
    from huggingface_hub.utils import disable_progress_bars

    from cogitron.hf_export import export_hf_checkpoint

    # Background shells can have an invalid stderr handle; hub progress bars
    # would otherwise raise OSError while flushing during a large upload.
    disable_progress_bars()

    ckpt = Path(checkpoint)
    if not ckpt.exists():
        raise FileNotFoundError(f"checkpoint not found: {ckpt}")
    repo_id = _validate_repo_id(repo_id)

    sidecar_path = ckpt.with_suffix(".json")
    config_path = ckpt.with_suffix(".yaml")
    metrics_path = ckpt.parent / "metrics.jsonl"
    sidecar = _read_json(sidecar_path)
    metric = _read_latest_metric(metrics_path)
    step = sidecar.get("step", "latest")
    commit_message = message or f"Publish checkpoint step {step}"

    with TemporaryDirectory(prefix="cogitron-hf-") as tmp:
        manifest = export_hf_checkpoint(
            ckpt,
            tmp,
            tokenizer_dir=tokenizer_dir,
        )
        if log:
            log(
                f"exported Transformers weights · {manifest['params']:,} params · "
                f"{manifest['weights_bytes'] / 1_000_000:.1f} MB"
            )

        operations = [
            CommitOperationAdd(
                path_in_repo=name,
                path_or_fileobj=str(Path(tmp) / name),
            )
            for name in manifest["files"]
            if name != "README.md"
        ]

        for path in (ckpt, sidecar_path, config_path, metrics_path):
            if path.exists():
                operations.append(
                    CommitOperationAdd(path_in_repo=path.name, path_or_fileobj=str(path))
                )

        card = build_model_card(sidecar, metric, repo_id, dataset=dataset)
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
        "params": manifest["params"],
        "safetensors_bytes": manifest["weights_bytes"],
    }
