"""Small, testable top-1 Mixture-of-Experts feed-forward layer."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLU(nn.Module):
    """SwiGLU feed-forward network."""

    def __init__(self, emb_dim: int, hidden_dim: int | None = None, dropout: float = 0.0) -> None:
        super().__init__()
        hidden_dim = hidden_dim or (8 * emb_dim // 3)
        self.gate = nn.Linear(emb_dim, hidden_dim, bias=False)
        self.value = nn.Linear(emb_dim, hidden_dim, bias=False)
        self.out = nn.Linear(hidden_dim, emb_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.out(F.silu(self.gate(x)) * self.value(x)))


class Top1MoE(nn.Module):
    """Token-choice top-1 MoE with load-balancing and router z-losses.

    Returns (output, auxiliary_loss). Expert capacity/overflow is deliberately
    omitted in this first correctness-focused implementation.
    """

    def __init__(
        self,
        emb_dim: int,
        num_experts: int = 4,
        hidden_dim: int | None = None,
        dropout: float = 0.0,
        router_z_loss_coef: float = 1e-3,
    ) -> None:
        super().__init__()
        if num_experts < 2:
            raise ValueError("num_experts must be at least 2")
        self.num_experts = int(num_experts)
        self.router_z_loss_coef = float(router_z_loss_coef)
        self.router = nn.Linear(emb_dim, self.num_experts, bias=False)
        self.experts = nn.ModuleList(
            [SwiGLU(emb_dim, hidden_dim, dropout) for _ in range(self.num_experts)]
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        original_shape = x.shape
        flat = x.reshape(-1, original_shape[-1])
        router_logits = self.router(flat)
        router_probs = torch.softmax(router_logits.float(), dim=-1)
        selected = router_probs.argmax(dim=-1)
        weights = router_probs.gather(1, selected[:, None]).to(flat.dtype)

        output = torch.zeros_like(flat)
        for expert_id, expert in enumerate(self.experts):
            token_indices = torch.where(selected == expert_id)[0]
            if token_indices.numel() == 0:
                continue
            expert_output = expert(flat.index_select(0, token_indices))
            output.index_add_(
                0,
                token_indices,
                expert_output * weights.index_select(0, token_indices),
            )

        assignment = F.one_hot(selected, self.num_experts).float()
        importance = router_probs.mean(dim=0)
        load = assignment.mean(dim=0)
        balance_loss = self.num_experts * torch.sum(importance * load)
        z_loss = torch.logsumexp(router_logits.float(), dim=-1).square().mean()
        aux_loss = balance_loss + self.router_z_loss_coef * z_loss
        return output.reshape(original_shape), aux_loss
