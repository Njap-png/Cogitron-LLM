from __future__ import annotations

import pytest
import torch
from torch import nn

from cogitron.model.gpt import GPTModel, generate_text


class FixedLogitsModel(nn.Module):
    def __init__(self, logits: list[float]) -> None:
        super().__init__()
        self.register_buffer("fixed_logits", torch.tensor(logits, dtype=torch.float32))

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.fixed_logits.view(1, 1, -1).expand(token_ids.size(0), token_ids.size(1), -1)


def test_repetition_penalty_downweights_seen_tokens():
    model = FixedLogitsModel([10.0, 9.0, 1.0])
    result = generate_text(model, torch.tensor([[0]]), 1, 8, temperature=0, top_k=None, repetition_penalty=2.0)
    assert result.tolist() == [[0, 1]]


def test_top_p_sampling_is_reproducible_with_seed():
    model = FixedLogitsModel([4.0, 3.0, 2.0, 1.0])
    prompt = torch.tensor([[0]])
    first = generate_text(model, prompt, 8, 8, top_k=None, top_p=0.75, seed=123)
    second = generate_text(model, prompt, 8, 8, top_k=None, top_p=0.75, seed=123)
    assert torch.equal(first, second)
    assert set(first[0, 1:].tolist()).issubset({0, 1})


@pytest.mark.parametrize("top_p", [0.0, -0.1, 1.1])
def test_invalid_top_p_is_rejected(top_p: float):
    with pytest.raises(ValueError, match="top_p"):
        generate_text(FixedLogitsModel([1.0, 0.0]), torch.tensor([[0]]), 1, 8, top_p=top_p)


def test_invalid_repetition_penalty_is_rejected():
    with pytest.raises(ValueError, match="repetition_penalty"):
        generate_text(FixedLogitsModel([1.0, 0.0]), torch.tensor([[0]]), 1, 8, repetition_penalty=0)


def test_minimum_generation_length_suppresses_eos():
    model = FixedLogitsModel([5.0, 1.0])
    result = generate_text(model, torch.tensor([[0]]), 3, 8, temperature=0, top_k=None, eos_id=0, min_new_tokens=2)
    assert result.shape[1] >= 3


def test_stop_sequence_includes_stop_tokens_and_stops():
    model = FixedLogitsModel([0.0, 5.0, 1.0])
    result = generate_text(model, torch.tensor([[0]]), 8, 16, temperature=0, top_k=None, stop_sequences=[[1, 1]])
    assert result.tolist() == [[0, 1, 1]]


def test_empty_stop_sequence_is_rejected():
    with pytest.raises(ValueError, match="stop_sequences"):
        generate_text(FixedLogitsModel([1.0, 0.0]), torch.tensor([[0]]), 1, 8, stop_sequences=[[]])


def test_generation_restores_model_mode_after_success():
    model = FixedLogitsModel([2.0, 1.0])
    model.train()
    generate_text(model, torch.tensor([[0]]), 2, 8, temperature=0, top_k=None)
    assert model.training is True

    model.eval()
    generate_text(model, torch.tensor([[0]]), 2, 8, temperature=0, top_k=None)
    assert model.training is False


@pytest.mark.parametrize("kwargs, message", [
    ({"temperature": float("nan")}, "temperature"),
    ({"temperature": float("inf")}, "temperature"),
    ({"repetition_penalty": float("nan")}, "repetition_penalty"),
    ({"repetition_penalty": float("inf")}, "repetition_penalty"),
    ({"top_p": float("nan")}, "top_p"),
    ({"top_k": -1}, "top_k"),
])
def test_generation_rejects_nonfinite_or_invalid_sampling_settings(kwargs, message):
    with pytest.raises(ValueError, match=message):
        generate_text(FixedLogitsModel([1.0, 0.0]), torch.tensor([[0]]), 1, 8, **kwargs)


@pytest.mark.parametrize("kwargs, message", [
    ({"eos_id": 2}, "eos_id"),
    ({"stop_sequences": [[0, 2]]}, "stop_sequences"),
])
def test_generation_rejects_special_token_ids_outside_vocabulary(kwargs, message):
    with pytest.raises(ValueError, match=message):
        generate_text(FixedLogitsModel([1.0, 0.0]), torch.tensor([[0]]), 1, 8, **kwargs)


def test_generation_rejects_invalid_prompt_token_ids():
    with pytest.raises(ValueError, match="outside the model vocabulary"):
        generate_text(FixedLogitsModel([1.0, 0.0]), torch.tensor([[2]]), 1, 8)
    with pytest.raises(ValueError, match="non-empty 2D"):
        generate_text(FixedLogitsModel([1.0, 0.0]), torch.empty((1, 0), dtype=torch.long), 1, 8)


class ModeRecordingModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("fixed_logits", torch.tensor([1.0, 0.0]))
        self.modes: list[bool] = []

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        self.modes.append(self.training)
        return self.fixed_logits.view(1, 1, -1).expand(token_ids.size(0), token_ids.size(1), -1)


def test_generation_without_cfg_probes_vocabulary_in_eval_mode():
    model = ModeRecordingModel().train()
    result = generate_text(model, torch.tensor([[0]]), 1, 8, temperature=0, top_k=None)
    assert result.tolist() == [[0, 0]]
    assert model.modes and not any(model.modes)
    assert model.training is True


def test_generation_rejects_context_larger_than_model_context():
    model = GPTModel({
        "vocab_size": 8, "context_length": 8, "emb_dim": 8,
        "n_heads": 2, "n_layers": 1, "drop_rate": 0.0,
    })
    with pytest.raises(ValueError, match="context_length"):
        generate_text(model, torch.tensor([[0]]), 1, 9)
