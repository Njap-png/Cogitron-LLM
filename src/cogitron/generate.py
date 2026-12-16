from __future__ import annotations

from pathlib import Path

import torch

from cogitron.data.tokenizer import CogitronTokenizer
from cogitron.model.gpt import GPTModel, generate_text, generate_text_stream
from cogitron.utils import resolve_device


def _load_checkpoint_model(checkpoint: str | Path, device: torch.device) -> GPTModel:
    """Load a native checkpoint with a clear error for corrupt or mismatched payloads."""
    path = Path(checkpoint)
    try:
        ckpt = torch.load(path, map_location=device, weights_only=False)
    except Exception as exc:
        raise ValueError(f"could not read checkpoint: {path}") from exc
    if not isinstance(ckpt, dict):
        raise ValueError(f"invalid checkpoint at {path}: expected a mapping")
    model_cfg, state = ckpt.get("model_cfg"), ckpt.get("model_state")
    if not isinstance(model_cfg, dict) or not isinstance(state, dict) or not state:
        raise ValueError(f"invalid checkpoint at {path}: missing model_cfg or model_state")
    try:
        model = GPTModel(model_cfg)
        model.load_state_dict(state)
    except Exception as exc:
        raise ValueError(f"checkpoint at {path} does not match its model_cfg") from exc
    return model.to(device)


def _load_tokenizer(tokenizer_dir: str | Path, model: GPTModel) -> CogitronTokenizer:
    """Reject tokenizer/model vocabulary mismatches before encoding prompts."""
    tokenizer = CogitronTokenizer.load(tokenizer_dir)
    expected = int(model.cfg["vocab_size"])
    if int(tokenizer.vocab_size) != expected:
        raise ValueError(
            f"tokenizer vocabulary size {tokenizer.vocab_size} does not match "
            f"model vocabulary size {expected}"
        )
    return tokenizer


def generate_from_checkpoint(
    checkpoint: str | Path,
    prompt: str,
    *,
    tokenizer_dir: str | Path,
    max_new_tokens: int = 100,
    temperature: float = 1.0,
    top_k: int | None = 50,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    seed: int | None = None,
    device_name: str = "auto",
    eos_id: int | None = None,
    min_new_tokens: int = 0,
    stop_sequences: list[str] | None = None,
) -> str:
    device = resolve_device(device_name)
    model = _load_checkpoint_model(checkpoint, device).eval()
    tokenizer = _load_tokenizer(tokenizer_dir, model)
    context = int(model.cfg["context_length"])
    # Truncate during tokenization so Transformers never sees an overlong sequence.
    ids = tokenizer.encode(prompt, max_length=context)
    idx = torch.tensor([ids or [0]], dtype=torch.long, device=device)
    if eos_id is None:
        eos_id = tokenizer.eos_token_id

    out = generate_text(
        model,
        idx,
        max_new_tokens=max_new_tokens,
        context_size=context,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        seed=seed,
        eos_id=eos_id,
        min_new_tokens=min_new_tokens,
        stop_sequences=[tokenizer.encode(s) for s in (stop_sequences or [])],
    )
    return tokenizer.decode(out[0].tolist())


def stream_from_checkpoint(checkpoint: str | Path, prompt: str, *, tokenizer_dir: str | Path,
                           max_new_tokens: int = 100, temperature: float = 1.0,
                           top_k: int | None = 50, top_p: float = 1.0,
                           repetition_penalty: float = 1.0, seed: int | None = None,
                           device_name: str = "auto", eos_id: int | None = None,
                           min_new_tokens: int = 0, stop_sequences: list[str] | None = None):
    """Yield decoded fragments as generated tokens become available."""
    device = resolve_device(device_name)
    model = _load_checkpoint_model(checkpoint, device).eval()
    tokenizer = _load_tokenizer(tokenizer_dir, model)
    context = int(model.cfg["context_length"])
    ids = tokenizer.encode(prompt, max_length=context)
    idx = torch.tensor([ids or [0]], dtype=torch.long, device=device)
    if eos_id is None:
        eos_id = tokenizer.eos_token_id
    previous = tokenizer.decode(idx[0].tolist())
    for token in generate_text_stream(
        model, idx, max_new_tokens, context, temperature=temperature, top_k=top_k,
        top_p=top_p, repetition_penalty=repetition_penalty, seed=seed, eos_id=eos_id,
        min_new_tokens=min_new_tokens,
        stop_sequences=[tokenizer.encode(s) for s in (stop_sequences or [])],
    ):
        idx = torch.cat((idx, token), dim=1)
        current = tokenizer.decode(idx[0].tolist())
        fragment = current[len(previous):]
        previous = current
        if fragment:
            yield fragment
