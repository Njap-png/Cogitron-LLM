"""Cogitron's initial dense/MoE encoder-decoder Transformer.

This module is intentionally separate from the legacy GPT implementation.
It provides a correctness-first reference model; optimized attention kernels,
incremental decoder caching, and distributed expert execution are later stages.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from cogitron.model.moe import SwiGLU, Top1MoE


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x * scale.to(x.dtype)) * self.weight


def _apply_rope(x: torch.Tensor) -> torch.Tensor:
    """Apply RoPE to [batch, heads, sequence, head_dim] using local positions."""
    head_dim = x.size(-1)
    if head_dim % 2:
        raise ValueError("RoPE requires an even attention head dimension")
    seq_len = x.size(-2)
    inv_freq = 1.0 / (
        10000 ** (torch.arange(0, head_dim, 2, device=x.device, dtype=torch.float32) / head_dim)
    )
    positions = torch.arange(seq_len, device=x.device, dtype=torch.float32)
    angles = torch.outer(positions, inv_freq)
    cos = angles.cos().to(x.dtype)[None, None, :, :]
    sin = angles.sin().to(x.dtype)[None, None, :, :]
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


class MultiHeadAttention(nn.Module):
    """Scaled-dot-product attention with optional grouped-query KV heads."""

    def __init__(
        self,
        emb_dim: int,
        num_heads: int,
        num_kv_heads: int | None = None,
        dropout: float = 0.0,
        use_rope: bool = False,
    ) -> None:
        super().__init__()
        num_kv_heads = num_heads if num_kv_heads is None else num_kv_heads
        if emb_dim % num_heads:
            raise ValueError("emb_dim must be divisible by num_heads")
        if num_heads % num_kv_heads:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = emb_dim // num_heads
        if use_rope and self.head_dim % 2:
            raise ValueError("RoPE requires an even attention head dimension")
        self.use_rope = use_rope
        self.dropout = float(dropout)
        self.q_proj = nn.Linear(emb_dim, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(emb_dim, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(emb_dim, num_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(emb_dim, emb_dim, bias=False)

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor | None = None,
        key_mask: torch.Tensor | None = None,
        causal: bool = False,
        apply_rope: bool = False,
    ) -> torch.Tensor:
        key_value = query if key_value is None else key_value
        batch, query_len, _ = query.shape
        key_len = key_value.size(1)
        q = self.q_proj(query).view(batch, query_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key_value).view(batch, key_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(key_value).view(batch, key_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if apply_rope and self.use_rope:
            q, k = _apply_rope(q), _apply_rope(k)
        if self.num_kv_heads != self.num_heads:
            repeats = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(repeats, dim=1)
            v = v.repeat_interleave(repeats, dim=1)

        allowed = None
        if key_mask is not None:
            if key_mask.shape != (batch, key_len):
                raise ValueError("key_mask must have shape [batch, key_length]")
            allowed = key_mask.to(device=query.device, dtype=torch.bool)[:, None, None, :]
        if causal:
            causal_mask = torch.ones(query_len, key_len, device=query.device, dtype=torch.bool).tril(
                diagonal=key_len - query_len
            )[None, None, :, :]
            allowed = causal_mask if allowed is None else (allowed & causal_mask)

        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=allowed,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).contiguous().view(batch, query_len, -1)
        return self.out_proj(attended)


class FeedForward(nn.Module):
    def __init__(
        self,
        emb_dim: int,
        hidden_dim: int,
        dropout: float,
        moe_experts: int = 0,
        router_z_loss_coef: float = 1e-3,
    ) -> None:
        super().__init__()
        self.moe = Top1MoE(
            emb_dim, moe_experts, hidden_dim, dropout, router_z_loss_coef
        ) if moe_experts else None
        self.dense = None if self.moe else SwiGLU(emb_dim, hidden_dim, dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.moe is not None:
            return self.moe(x)
        return self.dense(x), x.new_zeros(())


class EncoderLayer(nn.Module):
    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        dim = int(cfg["emb_dim"])
        self.norm1 = RMSNorm(dim)
        self.attn = MultiHeadAttention(
            dim, int(cfg["n_heads"]), int(cfg.get("n_kv_heads", cfg["n_heads"])),
            float(cfg.get("drop_rate", 0.0)), bool(cfg.get("use_rope", True)),
        )
        self.norm2 = RMSNorm(dim)
        self.ff = FeedForward(
            dim, int(cfg["ffn_dim"]), float(cfg.get("drop_rate", 0.0)),
            int(cfg.get("moe_experts", 0)), float(cfg.get("router_z_loss_coef", 1e-3)),
        )
        self.dropout = nn.Dropout(float(cfg.get("drop_rate", 0.0)))

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        x = x + self.dropout(self.attn(self.norm1(x), key_mask=attention_mask, apply_rope=True))
        ff, aux = self.ff(self.norm2(x))
        return x + self.dropout(ff), aux


class DecoderLayer(nn.Module):
    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        dim = int(cfg["emb_dim"])
        heads = int(cfg["n_heads"])
        kv_heads = int(cfg.get("n_kv_heads", heads))
        dropout = float(cfg.get("drop_rate", 0.0))
        self.norm1 = RMSNorm(dim)
        self.self_attn = MultiHeadAttention(dim, heads, kv_heads, dropout, bool(cfg.get("use_rope", True)))
        self.norm2 = RMSNorm(dim)
        self.cross_attn = MultiHeadAttention(dim, heads, kv_heads, dropout, False)
        self.norm3 = RMSNorm(dim)
        self.ff = FeedForward(
            dim, int(cfg["ffn_dim"]), dropout,
            int(cfg.get("moe_experts", 0)), float(cfg.get("router_z_loss_coef", 1e-3)),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        decoder_mask: torch.Tensor | None,
        encoder_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = x + self.dropout(
            self.self_attn(self.norm1(x), key_mask=decoder_mask, causal=True, apply_rope=True)
        )
        x = x + self.dropout(
            self.cross_attn(self.norm2(x), key_value=memory, key_mask=encoder_mask)
        )
        ff, aux = self.ff(self.norm3(x))
        return x + self.dropout(ff), aux


class CogitronSeq2Seq(nn.Module):
    """Encoder-decoder model. Pass source IDs and shifted decoder input IDs."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        self.cfg = dict(cfg)
        vocab = int(cfg["vocab_size"])
        dim = int(cfg["emb_dim"])
        if dim % int(cfg["n_heads"]):
            raise ValueError("emb_dim must be divisible by n_heads")
        if int(cfg.get("n_kv_heads", cfg["n_heads"])) <= 0:
            raise ValueError("n_kv_heads must be positive")
        if int(cfg["n_heads"]) % int(cfg.get("n_kv_heads", cfg["n_heads"])):
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if bool(cfg.get("use_rope", True)) and (dim // int(cfg["n_heads"])) % 2:
            raise ValueError("RoPE requires an even attention head dimension")
        self.max_source_length = int(cfg["max_source_length"])
        self.max_target_length = int(cfg["max_target_length"])
        self.shared_embeddings = nn.Embedding(vocab, dim)
        self.embedding_dropout = nn.Dropout(float(cfg.get("drop_rate", 0.0)))
        layer_cfg = dict(cfg)
        layer_cfg["ffn_dim"] = int(cfg.get("ffn_dim", 4 * dim))
        self.encoder = nn.ModuleList([EncoderLayer(layer_cfg) for _ in range(int(cfg["encoder_layers"]))])
        self.decoder = nn.ModuleList([DecoderLayer(layer_cfg) for _ in range(int(cfg["decoder_layers"]))])
        self.encoder_norm = RMSNorm(dim)
        self.decoder_norm = RMSNorm(dim)
        self.tie_embeddings = bool(cfg.get("tie_embeddings", True))
        self.scale_tied_embeddings = bool(cfg.get("scale_tied_embeddings", False))
        self.lm_head = nn.Linear(dim, vocab, bias=False)
        if self.tie_embeddings:
            self.lm_head.weight = self.shared_embeddings.weight

    def encode(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if input_ids.ndim != 2 or input_ids.size(1) > self.max_source_length:
            raise ValueError("input_ids must be [batch, source_length] within max_source_length")
        if attention_mask is not None and attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask must match input_ids shape")
        x = self.embedding_dropout(self.shared_embeddings(input_ids))
        losses = []
        for layer in self.encoder:
            x, aux = layer(x, attention_mask)
            losses.append(aux)
        memory = self.encoder_norm(x)
        aux_loss = torch.stack(losses).mean() if losses else memory.new_zeros(())
        return memory, aux_loss

    def decode(
        self,
        decoder_input_ids: torch.Tensor,
        memory: torch.Tensor,
        encoder_attention_mask: torch.Tensor | None = None,
        decoder_attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if decoder_input_ids.ndim != 2 or decoder_input_ids.size(1) > self.max_target_length:
            raise ValueError("decoder_input_ids must be [batch, target_length] within max_target_length")
        if decoder_attention_mask is not None and decoder_attention_mask.shape != decoder_input_ids.shape:
            raise ValueError("decoder_attention_mask must match decoder_input_ids shape")
        x = self.embedding_dropout(self.shared_embeddings(decoder_input_ids))
        losses = []
        for layer in self.decoder:
            x, aux = layer(x, memory, decoder_attention_mask, encoder_attention_mask)
            losses.append(aux)
        hidden = self.decoder_norm(x)
        # T5-style tied output scaling is optional for checkpoint compatibility.
        if self.tie_embeddings and self.scale_tied_embeddings:
            hidden = hidden * (self.shared_embeddings.embedding_dim ** -0.5)
        logits = self.lm_head(hidden)
        # PAD is also used as the decoder-start token in this T5-style setup.
        # With tied embeddings, that can make PAD's output logit spuriously
        # attractive. PAD is never a valid target, so exclude it from generation
        # and the softmax denominator whenever its ID is configured.
        pad_token_id = self.cfg.get("pad_token_id")
        if pad_token_id is not None:
            pad_token_id = int(pad_token_id)
            if not 0 <= pad_token_id < logits.size(-1):
                raise ValueError("pad_token_id must be inside the model vocabulary")
            logits = logits.clone()
            logits[..., pad_token_id] = torch.finfo(logits.dtype).min
        aux_loss = torch.stack(losses).mean() if losses else logits.new_zeros(())
        return logits, aux_loss

    def forward(
        self,
        input_ids: torch.Tensor,
        decoder_input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        decoder_attention_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        memory, encoder_aux = self.encode(input_ids, attention_mask)
        logits, decoder_aux = self.decode(
            decoder_input_ids, memory, attention_mask, decoder_attention_mask
        )
        return {
            "logits": logits,
            "aux_loss": encoder_aux + decoder_aux,
            # Exposed for optional prompt-conditioning objectives. This is the
            # same memory already consumed by the decoder, not a second encode.
            "encoder_memory": memory,
        }

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "CogitronSeq2Seq":
        return cls(cfg)
