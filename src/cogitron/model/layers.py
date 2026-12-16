"""Building blocks from *Build a Large Language Model (From Scratch)* (Ch. 3–4)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm(nn.Module):
    def __init__(self, emb_dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        x_norm = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * x_norm + self.shift


class RMSNorm(nn.Module):
    """RMSNorm with affine parameters compatible with legacy LayerNorm weights."""
    def __init__(self, emb_dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale * (x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)) + self.shift


def _make_norm(emb_dim: int, kind: str) -> nn.Module:
    if kind == "rmsnorm":
        return RMSNorm(emb_dim)
    if kind == "layernorm":
        return LayerNorm(emb_dim)
    raise ValueError("norm_type must be 'layernorm' or 'rmsnorm'")


def _apply_rope(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    dim = x.size(-1)
    if dim % 2:
        raise ValueError("RoPE requires an even attention head dimension")
    inv = 1.0 / (10000 ** (torch.arange(0, dim, 2, device=x.device, dtype=torch.float32) / dim))
    angles = positions.float().unsqueeze(-1) * inv.unsqueeze(0)
    cos, sin = angles.cos().to(x.dtype)[None, None], angles.sin().to(x.dtype)[None, None]
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


class GELU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (
            0.5
            * x
            * (
                1.0
                + torch.tanh(
                    torch.sqrt(torch.tensor(2.0 / torch.pi, device=x.device, dtype=x.dtype))
                    * (x + 0.044715 * torch.pow(x, 3))
                )
            )
        )


class FeedForward(nn.Module):
    def __init__(self, emb_dim: int, drop_rate: float) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(emb_dim, 4 * emb_dim),
            GELU(),
            nn.Linear(4 * emb_dim, emb_dim),
            nn.Dropout(drop_rate),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class MultiHeadAttention(nn.Module):
    """Causal multi-head self-attention (book Ch. 3)."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        context_length: int,
        dropout: float,
        num_heads: int,
        qkv_bias: bool = False,
        use_rope: bool = False,
    ) -> None:
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout_p = float(dropout)
        self.context_length = int(context_length)
        self.use_rope = bool(use_rope)

    def _project(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, num_tokens, _ = x.shape
        queries = self.W_query(x).view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        keys = self.W_key(x).view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        values = self.W_value(x).view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        return queries, keys, values

    def forward_with_cache(self, x, past_key_value=None):
        queries, keys, values = self._project(x)
        past_len = 0
        if past_key_value is not None:
            past_keys, past_values = past_key_value
            past_len = past_keys.size(-2)
        if self.use_rope:
            positions = torch.arange(past_len, past_len + queries.size(-2), device=x.device)
            queries, keys = _apply_rope(queries, positions), _apply_rope(keys, positions)
        if past_key_value is not None:
            keys = torch.cat((past_keys, keys), dim=-2)
            values = torch.cat((past_values, values), dim=-2)
        total_len = past_len + queries.size(-2)
        if total_len > self.context_length:
            raise ValueError(f"Cached sequence length {total_len} exceeds context_length {self.context_length}")
        context = F.scaled_dot_product_attention(
            queries, keys, values, dropout_p=0.0,
            is_causal=past_key_value is None and queries.size(-2) > 1,
        ).transpose(1, 2)
        b, num_tokens, _, _ = context.shape
        context = context.contiguous().view(b, num_tokens, self.d_out)
        return self.out_proj(context), (keys, values)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, num_tokens, _ = x.shape
        queries, keys, values = self._project(x)
        if self.use_rope:
            positions = torch.arange(num_tokens, device=x.device)
            queries, keys = _apply_rope(queries, positions), _apply_rope(keys, positions)

        if num_tokens > self.context_length:
            raise ValueError(
                f"Sequence length {num_tokens} exceeds context_length {self.context_length}"
            )
        # PyTorch SDPA selects the fastest supported kernel (Flash / memory-efficient
        # / math) while preserving causal masking and training-time attention dropout.
        context = F.scaled_dot_product_attention(
            queries,
            keys,
            values,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=True,
        ).transpose(1, 2)
        context = context.contiguous().view(b, num_tokens, self.d_out)
        return self.out_proj(context)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        emb_dim: int,
        n_heads: int,
        context_length: int,
        drop_rate: float,
        qkv_bias: bool,
        norm_type: str = "layernorm",
        use_rope: bool = False,
    ) -> None:
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=emb_dim,
            d_out=emb_dim,
            context_length=context_length,
            dropout=drop_rate,
            num_heads=n_heads,
            qkv_bias=qkv_bias,
            use_rope=use_rope,
        )
        self.ff = FeedForward(emb_dim, drop_rate)
        self.norm1 = _make_norm(emb_dim, norm_type)
        self.norm2 = _make_norm(emb_dim, norm_type)
        self.drop_shortcut = nn.Dropout(drop_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x = x + shortcut

        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut
        return x

    def forward_with_cache(self, x, past_key_value=None):
        shortcut = x
        attended, present = self.att.forward_with_cache(self.norm1(x), past_key_value)
        x = shortcut + self.drop_shortcut(attended)
        x = x + self.drop_shortcut(self.ff(self.norm2(x)))
        return x, present
