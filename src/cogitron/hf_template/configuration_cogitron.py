"""Remote-code configuration for Cogitron checkpoints on the Hugging Face Hub."""

from __future__ import annotations

from transformers import PretrainedConfig


class CogitronConfig(PretrainedConfig):
    """Configuration for the from-scratch Cogitron GPT model."""

    model_type = "cogitron"

    def __init__(
        self,
        vocab_size: int = 50257,
        context_length: int = 64,
        emb_dim: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        drop_rate: float = 0.1,
        qkv_bias: bool = False,
        position_embedding: str = "learned",
        norm_type: str = "layernorm",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.vocab_size = int(vocab_size)
        self.context_length = int(context_length)
        self.emb_dim = int(emb_dim)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.drop_rate = float(drop_rate)
        self.qkv_bias = bool(qkv_bias)
        self.position_embedding = str(position_embedding)
        self.norm_type = str(norm_type)
        self.is_decoder = True

        # Standard Transformers names, kept in sync for tooling and model viewers.
        self.hidden_size = self.emb_dim
        self.num_hidden_layers = self.n_layers
        self.num_attention_heads = self.n_heads
        self.n_positions = self.context_length
        self.max_position_embeddings = self.context_length
        self.intermediate_size = 4 * self.emb_dim
        self.hidden_act = "gelu"
        self.layer_norm_eps = 1e-5


__all__ = ["CogitronConfig"]
