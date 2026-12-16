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


def _native_tokenizer_metadata(tokenizer_dir: Path, vocab_size: int) -> dict[str, Any]:
    """Read native BPE metadata, including legacy dirs without an HF config."""
    meta_path = tokenizer_dir / "cogitron_tokenizer.json"
    tokenizer_path = tokenizer_dir / "tokenizer.json"
    if not meta_path.is_file() or not tokenizer_path.is_file():
        return {}
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(meta, dict) or meta.get("backend") != "train_bpe":
        return {}
    from tokenizers import Tokenizer

    try:
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
    except Exception:  # noqa: BLE001 - malformed native metadata is optional for export
        return {}
    tokenizer_vocab = tokenizer.get_vocab_size()
    if tokenizer_vocab != vocab_size:
        raise ValueError(
            f"tokenizer vocabulary size {tokenizer_vocab} does not match "
            f"model vocabulary size {vocab_size}"
        )
    eos_token = meta.get("eos_token")
    eos_id = tokenizer.token_to_id(eos_token) if isinstance(eos_token, str) else None
    if eos_id is not None and not 0 <= int(eos_id) < vocab_size:
        raise ValueError("tokenizer eos_token_id is outside the model vocabulary")
    return {
        "eos_id": None if eos_id is None else int(eos_id),
        "eos_token": eos_token if eos_id is not None else None,
        "native_train_bpe": True,
    }


def _tokenizer_metadata(tokenizer_dir: Path, vocab_size: int) -> dict[str, Any]:
    """Read EOS metadata and reject tokenizer/model vocabulary mismatches."""
    native_metadata = _native_tokenizer_metadata(tokenizer_dir, vocab_size)
    if native_metadata:
        return native_metadata
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True)
    except Exception:  # noqa: BLE001 - non-native tokenizers are optional for export
        return {}
    tokenizer_vocab = len(tokenizer)
    if tokenizer_vocab != vocab_size:
        raise ValueError(
            f"tokenizer vocabulary size {tokenizer_vocab} does not match "
            f"model vocabulary size {vocab_size}"
        )
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None and not 0 <= int(eos_id) < vocab_size:
        raise ValueError("tokenizer eos_token_id is outside the model vocabulary")
    return {
        "eos_id": None if eos_id is None else int(eos_id),
        "eos_token": getattr(tokenizer, "eos_token", None),
        "native_train_bpe": False,
    }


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

    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise ValueError(f"could not read checkpoint: {ckpt_path}") from exc
    if not isinstance(ckpt, dict):
        raise ValueError("checkpoint payload must be a dictionary")
    raw_cfg = ckpt.get("model_cfg")
    state = ckpt.get("model_state")
    if not isinstance(raw_cfg, dict) or not isinstance(state, dict) or not state:
        raise ValueError("checkpoint must contain model_cfg and a non-empty model_state")
    model_cfg = dict(raw_cfg)
    required_cfg = ("vocab_size", "context_length", "emb_dim", "n_heads", "n_layers")
    try:
        dimensions = {key: int(model_cfg[key]) for key in required_cfg}
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("checkpoint model_cfg is missing valid architecture dimensions") from exc
    if any(value < 1 for value in dimensions.values()):
        raise ValueError("checkpoint architecture dimensions must be positive")
    if dimensions["emb_dim"] % dimensions["n_heads"]:
        raise ValueError("checkpoint emb_dim must be divisible by n_heads")
    if step is not None and (isinstance(step, bool) or not isinstance(step, int) or step < 0):
        raise ValueError("step must be a non-negative integer")
    checkpoint_step = ckpt.get("step", 0)
    if isinstance(checkpoint_step, bool) or not isinstance(checkpoint_step, int) or checkpoint_step < 0:
        raise ValueError("checkpoint step must be a non-negative integer")
    for name, tensor in state.items():
        if not isinstance(name, str) or not isinstance(tensor, torch.Tensor):
            raise ValueError("checkpoint model_state must map parameter names to tensors")
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"checkpoint tensor {name!r} contains non-finite values")
    from cogitron.model.gpt import GPTModel
    try:
        GPTModel(model_cfg).load_state_dict(state, strict=True)
    except Exception as exc:
        raise ValueError("checkpoint model_state does not match model_cfg") from exc
    if tokenizer_dir is not None and not Path(tokenizer_dir).is_dir():
        raise FileNotFoundError(f"tokenizer directory not found: {tokenizer_dir}")
    # Validate tokenizer metadata before creating any output files.
    tokenizer_metadata = (
        _tokenizer_metadata(Path(tokenizer_dir), dimensions["vocab_size"])
        if tokenizer_dir
        else {}
    )
    eos_id = tokenizer_metadata.get("eos_id")

    weights = {
        name: tensor.detach().to("cpu").contiguous().clone()
        for name, tensor in state.items()
        # The causal mask is a non-persistent buffer and is recreated on load.
        if not name.endswith("mask")
    }

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_file(weights, str(out / "model.safetensors"), metadata={"format": "pt"})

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
        for file in sorted(src.iterdir()):
            if file.is_file():
                shutil.copyfile(file, out / file.name)
                tokenizer_files.append(file.name)
        if tokenizer_metadata.get("native_train_bpe") and "tokenizer_config.json" not in tokenizer_files:
            fast_config: dict[str, Any] = {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "unk_token": None,
                "clean_up_tokenization_spaces": False,
            }
            eos_token = tokenizer_metadata.get("eos_token")
            if eos_token:
                fast_config["bos_token"] = eos_token
                fast_config["eos_token"] = eos_token
            (out / "tokenizer_config.json").write_text(
                json.dumps(fast_config, indent=2) + "\n", encoding="utf-8"
            )
            tokenizer_files.append("tokenizer_config.json")

    files = sorted(path.name for path in out.iterdir() if path.is_file())
    total_params = sum(int(tensor.numel()) for tensor in weights.values())
    return {
        "out_dir": str(out),
        "files": files,
        "tokenizer_files": tokenizer_files,
        "step": int(step if step is not None else checkpoint_step),
        "params": total_params,
        "weights_bytes": (out / "model.safetensors").stat().st_size,
    }


__all__ = ["export_hf_checkpoint"]
