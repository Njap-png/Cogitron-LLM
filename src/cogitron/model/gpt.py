"""GPT model from scratch (book Ch. 4) + generation helper (Ch. 5)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from cogitron.model.layers import LayerNorm, TransformerBlock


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
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = LayerNorm(emb_dim)
        self.out_head = nn.Linear(emb_dim, vocab_size, bias=False)

    def forward(self, in_idx: torch.Tensor) -> torch.Tensor:
        _, seq_len = in_idx.shape
        if seq_len > self.cfg["context_length"]:
            raise ValueError(
                f"Sequence length {seq_len} exceeds context_length {self.cfg['context_length']}"
            )
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = self.drop_emb(tok_embeds + pos_embeds)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        return self.out_head(x)

    @classmethod
    def from_config(cls, model_cfg: dict[str, Any]) -> "GPTModel":
        return cls(model_cfg)


@torch.no_grad()
def generate_text(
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
) -> torch.Tensor:
    """Generate tokens with optional top-k/top-p sampling and repetition control."""
    if not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be in the interval (0, 1].")
    if repetition_penalty <= 0.0:
        raise ValueError("repetition_penalty must be greater than 0.")
    if context_size <= 0:
        raise ValueError("context_size must be positive.")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens cannot be negative.")

    model.eval()
    generator = None
    if seed is not None:
        generator = torch.Generator(device=idx.device)
        generator.manual_seed(seed)

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        logits = model(idx_cond)[:, -1, :]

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

        if eos_id is not None and torch.all(idx_next.view(-1) == eos_id):
            break

        idx = torch.cat((idx, idx_next), dim=1)
    return idx
