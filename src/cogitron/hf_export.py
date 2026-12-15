"""Convert native Cogitron checkpoints into the standard Hugging Face layout.

A converted directory contains weights-only ``model.safetensors``, ``config.json``
with an ``auto_map`` for remote code, the two remote-code files, and optionally
the tokenizer. It can be loaded with::

    AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True)
    AutoTokenizer.from_pretrained(path)
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

TEMPLATE_DIR = Path(__file__).resolve().parent / "hf_template"
TEMPLATE_FILES = ("configuration_cogitron.py", "modeling_cogitron.py")


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _eos_token_id(tokenizer_dir: Path) -> int | None:
    """Read the EOS id without requiring a network call."""
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True)
    except Exception:  # noqa: BLE001 - tokenizer metadata is optional for export
        return None
    return getattr(tokenizer, "eos_token_id", None)


def export_hf_checkpoint(
    checkpoint: str | Path,
    out_dir: str | Path,
    *,
    tokenizer_dir: str | Path | None = None,
    step: int | None = None,
) -> dict[str, Any]:
    """Write a checkpoint in Transformers format and return a manifest."""
    import torch
    from safetensors.torch import save_file

    ckpt_path = Path(checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_cfg = dict(ckpt.get("model_cfg") or {})
    state = ckpt.get("model_state")
    if not state:
        raise ValueError(f"checkpoint has no model_state: {ckpt_path}")

    weights = {
        name: tensor.detach().to("cpu").contiguous().clone()
        for name, tensor in state.items()
        # The causal mask is a non-persistent buffer and is recreated on load.
        if not name.endswith("mask")
    }

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_file(weights, str(out / "model.safetensors"), metadata={"format": "pt"})

    eos_id = _eos_token_id(Path(tokenizer_dir)) if tokenizer_dir else None
    config: dict[str, Any] = {
        "architectures": ["CogitronForCausalLM"],
        "model_type": "cogitron",
        "auto_map": {
            "AutoConfig": "configuration_cogitron.CogitronConfig",
            "AutoModel": "modeling_cogitron.CogitronForCausalLM",
            "AutoModelForCausalLM": "modeling_cogitron.CogitronForCausalLM",
        },
        "dtype": "float32",
        "vocab_size": int(model_cfg["vocab_size"]),
        "context_length": int(model_cfg["context_length"]),
        "emb_dim": int(model_cfg["emb_dim"]),
        "n_heads": int(model_cfg["n_heads"]),
        "n_layers": int(model_cfg["n_layers"]),
        "drop_rate": float(model_cfg.get("drop_rate", 0.0)),
        "qkv_bias": bool(model_cfg.get("qkv_bias", False)),
        "position_embedding": str(model_cfg.get("position_embedding", "learned")),
        "norm_type": str(model_cfg.get("norm_type", "layernorm")),
        "hidden_size": int(model_cfg["emb_dim"]),
        "num_hidden_layers": int(model_cfg["n_layers"]),
        "num_attention_heads": int(model_cfg["n_heads"]),
        "n_positions": int(model_cfg["context_length"]),
        "max_position_embeddings": int(model_cfg["context_length"]),
        "intermediate_size": 4 * int(model_cfg["emb_dim"]),
        "hidden_act": "gelu",
        "layer_norm_eps": 1e-5,
    }
    if eos_id is not None:
        config["bos_token_id"] = eos_id
        config["eos_token_id"] = eos_id
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    (out / "generation_config.json").write_text(
        json.dumps(
            {
                "bos_token_id": eos_id,
                "eos_token_id": eos_id,
                "do_sample": True,
                "temperature": 0.9,
                "top_k": 50,
                "use_cache": False,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    for name in TEMPLATE_FILES:
        shutil.copyfile(TEMPLATE_DIR / name, out / name)

    tokenizer_files: list[str] = []
    if tokenizer_dir:
        src = Path(tokenizer_dir)
        if not src.is_dir():
            raise FileNotFoundError(f"tokenizer directory not found: {src}")
        for file in sorted(src.iterdir()):
            if file.is_file():
                shutil.copyfile(file, out / file.name)
                tokenizer_files.append(file.name)

    files = sorted(path.name for path in out.iterdir() if path.is_file())
    total_params = sum(int(tensor.numel()) for tensor in weights.values())
    return {
        "out_dir": str(out),
        "files": files,
        "tokenizer_files": tokenizer_files,
        "step": int(step if step is not None else ckpt.get("step", 0) or 0),
        "params": total_params,
        "weights_bytes": (out / "model.safetensors").stat().st_size,
    }


__all__ = ["export_hf_checkpoint"]
