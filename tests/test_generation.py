from __future__ import annotations

import pytest
import torch
from torch import nn

from cogitron.model.gpt import generate_text


class FixedLogitsModel(nn.Module):
    def __init__(self, logits: list[float]) -> None:
        super().__init__()
        self.register_buffer("fixed_logits", torch.tensor(logits, dtype=torch.float32))

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.fixed_logits.view(1, 1, -1).expand(
            token_ids.size(0), token_ids.size(1), -1
        )


def test_repetition_penalty_downweights_seen_tokens():
    model = FixedLogitsModel([10.0, 9.0, 1.0])
    prompt = torch.tensor([[0]])

    result = generate_text(
        model,
        prompt,
        max_new_tokens=1,
        context_size=8,
        temperature=0,
        top_k=None,
        repetition_penalty=2.0,
    )

    assert result.tolist() == [[0, 1]]


def test_top_p_sampling_is_reproducible_with_seed():
    model = FixedLogitsModel([4.0, 3.0, 2.0, 1.0])
    prompt = torch.tensor([[4]])

    first = generate_text(
        model, prompt, max_new_tokens=8, context_size=8, top_k=None, top_p=0.75, seed=123
    )
    second = generate_text(
        model, prompt, max_new_tokens=8, context_size=8, top_k=None, top_p=0.75, seed=123
    )

    assert torch.equal(first, second)
    assert set(first[0, 1:].tolist()).issubset({0, 1})


@pytest.mark.parametrize("top_p", [0.0, -0.1, 1.1])
def test_invalid_top_p_is_rejected(top_p: float):
    with pytest.raises(ValueError, match="top_p"):
        generate_text(
            FixedLogitsModel([1.0, 0.0]),
            torch.tensor([[0]]),
            max_new_tokens=1,
            context_size=8,
            top_p=top_p,
        )


def test_invalid_repetition_penalty_is_rejected():
    with pytest.raises(ValueError, match="repetition_penalty"):
        generate_text(
            FixedLogitsModel([1.0, 0.0]),
            torch.tensor([[0]]),
            max_new_tokens=1,
            context_size=8,
            repetition_penalty=0,
        )
