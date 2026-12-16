"""GPT model from scratch (book Ch. 4) + generation helper (Ch. 5)."""

from __future__ import annotations

from typing import Any
import math

import torch
import torch.nn as nn

from cogitron.model.layers import TransformerBlock, _make_norm


class GPTModel(nn.Module):
    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        self.cfg = dict(cfg)
        vocab_size = int(cfg["vocab_size"])
        emb_dim = int(cfg["emb_dim"])
        context_length = int(cfg["context_length"])
        drop_rate = float(cfg["drop_rate"])
        n_layers = int(cfg["n_layers"])
        n_heads = int(cfg["n_heads"])
        qkv_bias = bool(cfg.get("qkv_bias", False))
        self.position_embedding = str(cfg.get("position_embedding", "learned")).lower()
        self.norm_type = str(cfg.get("norm_type", "layernorm")).lower()
        if self.position_embedding not in {"learned", "rope"}:
            raise ValueError("position_embedding must be 'learned' or 'rope'")
        if self.norm_type not in {"layernorm", "rmsnorm"}:
            raise ValueError("norm_type must be 'layernorm' or 'rmsnorm'")
        if self.position_embedding == "rope" and (emb_dim // n_heads) % 2:
            raise ValueError("RoPE requires an even attention head dimension")
        self.tok_emb = nn.Embedding(vocab_size, emb_dim)
        self.pos_emb = nn.Embedding(context_length, emb_dim)
        self.drop_emb = nn.Dropout(drop_rate)
        self.trf_blocks = nn.Sequential(
            *[
                TransformerBlock(
                    emb_dim=emb_dim,
                    n_heads=n_heads,
                    context_length=context_length,
                    drop_rate=drop_rate,
                    qkv_bias=qkv_bias,
                    norm_type=self.norm_type,
                    use_rope=self.position_embedding == "rope",
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = _make_norm(emb_dim, self.norm_type)
        self.out_head = nn.Linear(emb_dim, vocab_size, bias=False)

    def forward(self, in_idx: torch.Tensor) -> torch.Tensor:
        _, seq_len = in_idx.shape
        if seq_len > self.cfg["context_length"]:
            raise ValueError(
                f"Sequence length {seq_len} exceeds context_length {self.cfg['context_length']}"
            )
        tok_embeds = self.tok_emb(in_idx)
        if self.position_embedding == "learned":
            tok_embeds = tok_embeds + self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = self.drop_emb(tok_embeds)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        return self.out_head(x)

    def forward_with_cache(self, in_idx, past_key_values=None):
        """Run incremental inference while reusing each layer's key/value tensors."""
        _, seq_len = in_idx.shape
        past_len = past_key_values[0][0].size(-2) if past_key_values else 0
        total_len = past_len + seq_len
        if total_len > int(self.cfg["context_length"]):
            raise ValueError(f"Cached sequence length {total_len} exceeds context_length {self.cfg['context_length']}")
        positions = torch.arange(past_len, total_len, device=in_idx.device)
        tok_embeds = self.tok_emb(in_idx)
        if self.position_embedding == "learned":
            tok_embeds = tok_embeds + self.pos_emb(positions)
        x = self.drop_emb(tok_embeds)
        presents = []
        for i, block in enumerate(self.trf_blocks):
            past = past_key_values[i] if past_key_values is not None else None
            x, present = block.forward_with_cache(x, past)
            presents.append(present)
        return self.out_head(self.final_norm(x)), presents

    @classmethod
    def from_config(cls, model_cfg: dict[str, Any]) -> "GPTModel":
        return cls(model_cfg)


@torch.no_grad()
def _generate_text_impl(
    model: GPTModel,
    idx: torch.Tensor,
    max_new_tokens: int,
    context_size: int,
    temperature: float = 1.0,
    top_k: int | None = 50,
    eos_id: int | None = None,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    seed: int | None = None,
    min_new_tokens: int = 0,
    stop_sequences: list[list[int]] | None = None,
) -> torch.Tensor:
    """Generate tokens with optional top-k/top-p sampling and repetition control."""
    if not math.isfinite(float(temperature)):
        raise ValueError("temperature must be finite.")
    if not math.isfinite(float(top_p)) or not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be finite and in the interval (0, 1].")
    if not math.isfinite(float(repetition_penalty)) or repetition_penalty <= 0.0:
        raise ValueError("repetition_penalty must be finite and greater than 0.")
    if top_k is not None and top_k < 0:
        raise ValueError("top_k must be non-negative or None.")
    if context_size <= 0:
        raise ValueError("context_size must be positive.")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens cannot be negative.")
    if min_new_tokens < 0 or min_new_tokens > max_new_tokens:
        raise ValueError("min_new_tokens must be between 0 and max_new_tokens.")

    if idx.ndim != 2 or idx.size(0) == 0 or idx.size(1) == 0:
        raise ValueError("idx must be a non-empty 2D tensor.")
    if idx.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise ValueError("idx must contain integer token IDs.")
    if hasattr(model, "cfg"):
        vocab_size = int(model.cfg["vocab_size"])
        if context_size > int(model.cfg["context_length"]):
            raise ValueError("context_size cannot exceed the model context_length.")
    else:
        # The metadata probe must not run dropout or batch-norm updates in train mode.
        was_training = model.training
        model.eval()
        try:
            vocab_size = int(model(torch.zeros_like(idx[:, -1:])).size(-1))
        finally:
            model.train(was_training)
    if bool((idx < 0).any()) or bool((idx >= vocab_size).any()):
        raise ValueError("idx contains token IDs outside the model vocabulary.")
    if eos_id is not None and not 0 <= int(eos_id) < vocab_size:
        raise ValueError("eos_id must be within the model vocabulary.")
    normalized_stops = [list(stop) for stop in (stop_sequences or [])]
    if any(not stop for stop in normalized_stops):
        raise ValueError("stop_sequences cannot contain empty sequences.")
    if any(token < 0 or token >= vocab_size for stop in normalized_stops for token in stop):
        raise ValueError("stop_sequences contain token IDs outside the model vocabulary.")

    model.eval()
    generator = None
    if seed is not None:
        generator = torch.Generator(device=idx.device)
        generator.manual_seed(seed)

    past_key_values = None
    logits = None
    generated = 0
    finished = torch.zeros(idx.size(0), dtype=torch.bool, device=idx.device)
    for _ in range(max_new_tokens):
        if past_key_values is None or idx.size(1) > context_size:
            idx_cond = idx[:, -context_size:]
            if hasattr(model, "forward_with_cache"):
                all_logits, past_key_values = model.forward_with_cache(idx_cond)
                logits = all_logits[:, -1, :]
            else:
                logits = model(idx_cond)[:, -1, :]
        else:
            all_logits, past_key_values = model.forward_with_cache(idx[:, -1:], past_key_values)
            logits = all_logits[:, -1, :]

        if repetition_penalty != 1.0:
            for batch_index in range(idx.size(0)):
                seen_tokens = torch.unique(idx[batch_index])
                seen_logits = logits[batch_index, seen_tokens]
                adjusted = torch.where(
                    seen_logits < 0,
                    seen_logits * repetition_penalty,
                    seen_logits / repetition_penalty,
                )
                logits[batch_index, seen_tokens] = adjusted

        if generated < min_new_tokens and eos_id is not None:
            logits[:, eos_id] = float("-inf")
        if temperature > 0:
            logits = logits / temperature

        if top_k is not None and top_k > 0:
            top_logits, _ = torch.topk(logits, k=min(top_k, logits.size(-1)))
            min_val = top_logits[:, -1].unsqueeze(-1)
            logits = logits.masked_fill(logits < min_val, float("-inf"))

        if temperature <= 0:
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
                sorted_probs = torch.softmax(sorted_logits, dim=-1)
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                sorted_remove = cumulative_probs > top_p
                sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
                sorted_remove[..., 0] = False
                remove = torch.zeros_like(sorted_remove).scatter(
                    dim=-1, index=sorted_indices, src=sorted_remove
                )
                logits = logits.masked_fill(remove, float("-inf"))

            probs = torch.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1, generator=generator)

        # Keep already-finished batch rows stable while the remaining rows continue.
        if eos_id is not None:
            replacement = torch.full_like(idx_next, eos_id)
        else:
            replacement = idx[:, -1:]
        idx_next = torch.where(finished[:, None], replacement, idx_next)
        idx = torch.cat((idx, idx_next), dim=1)
        generated += 1

        if generated >= min_new_tokens:
            if eos_id is not None:
                finished |= idx_next.view(-1).eq(eos_id)
            for stop in normalized_stops:
                if idx.size(1) >= len(stop):
                    matched = torch.tensor(stop, dtype=idx.dtype, device=idx.device)
                    finished |= (idx[:, -len(stop):] == matched).all(dim=1)
        if bool(finished.all()):
            break
    return idx


def generate_text(*args: Any, **kwargs: Any) -> torch.Tensor:
    """Generate tokens without changing the caller's train/eval mode."""
    if args:
        model = args[0]
    else:
        model = kwargs["model"]
    was_training = model.training
    try:
        return _generate_text_impl(*args, **kwargs)
    finally:
        model.train(was_training)


@torch.no_grad()
def generate_text_batch(model: GPTModel, input_ids: torch.Tensor, max_new_tokens: int, context_size: int, **generation_kwargs: Any) -> torch.Tensor:
    """Generate a batch of equally-sized prompts in one model pass."""
    if input_ids.ndim != 2 or input_ids.size(0) == 0 or input_ids.size(1) == 0:
        raise ValueError("input_ids must be a non-empty 2D tensor")
    return generate_text(model, input_ids, max_new_tokens, context_size, **generation_kwargs)


@torch.no_grad()
def generate_text_stream(model, idx, max_new_tokens, context_size, **generation_kwargs):
    """Yield token tensors incrementally; use generate_text for maximum throughput."""
    eos_id = generation_kwargs.pop("eos_id", None)
    min_new_tokens = int(generation_kwargs.pop("min_new_tokens", 0))
    stops = [list(s) for s in generation_kwargs.pop("stop_sequences", [])]
    seed = generation_kwargs.pop("seed", None)
    if idx.ndim != 2 or idx.size(0) == 0 or idx.size(1) == 0:
        raise ValueError("idx must be a non-empty 2D tensor.")
    if idx.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise ValueError("idx must contain integer token IDs.")
    if context_size <= 0:
        raise ValueError("context_size must be positive.")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens cannot be negative.")
    if min_new_tokens < 0 or min_new_tokens > max_new_tokens:
        raise ValueError("min_new_tokens must be between 0 and max_new_tokens.")
    if any(not s for s in stops):
        raise ValueError("stop_sequences cannot contain empty sequences.")
    if hasattr(model, "cfg"):
        vocab_size = int(model.cfg["vocab_size"])
        if bool((idx < 0).any()) or bool((idx >= vocab_size).any()):
            raise ValueError("idx contains token IDs outside the model vocabulary.")
        if eos_id is not None and not 0 <= int(eos_id) < vocab_size:
            raise ValueError("eos_id must be within the model vocabulary.")
        if any(token < 0 or token >= vocab_size for stop in stops for token in stop):
            raise ValueError("stop_sequences contain token IDs outside the model vocabulary.")
        if context_size > int(model.cfg["context_length"]):
            raise ValueError("context_size cannot exceed the model context_length.")
    result = idx
    for step in range(max_new_tokens):
        output = generate_text(model, result, 1, context_size, eos_id=None,
                               seed=None if seed is None else seed + step, **generation_kwargs)
        token = output[:, -1:]
        result = torch.cat((result, token), dim=1)
        yield token
        if step + 1 >= min_new_tokens:
            if eos_id is not None and bool(token.eq(eos_id).all()):
                break
            if any(
                result.size(1) >= len(s)
                and bool((result[:, -len(s):] == torch.tensor(s, device=result.device)).all())
                for s in stops
            ):
                break
