import pytest
import torch

from cogitron.train.pretrain import (
    _rescale_partial_gradients,
    _validate_training_settings,
)


def test_training_settings_require_positive_accumulation_and_clip_norm():
    _validate_training_settings(1, 1.0)
    with pytest.raises(ValueError, match="grad_accum_steps"):
        _validate_training_settings(0, 1.0)
    with pytest.raises(ValueError, match="max_grad_norm"):
        _validate_training_settings(1, 0.0)
    with pytest.raises(ValueError, match="max_grad_norm"):
        _validate_training_settings(1, float("inf"))


def test_partial_accumulation_rescales_gradients_to_actual_microbatch_count():
    model = torch.nn.Linear(1, 1, bias=False)
    model.weight.grad = torch.tensor([[2.0]])

    _rescale_partial_gradients(model, grad_accum=4, microbatches=2)

    assert torch.equal(model.weight.grad, torch.tensor([[4.0]]))


def test_full_accumulation_window_is_not_rescaled():
    model = torch.nn.Linear(1, 1, bias=False)
    model.weight.grad = torch.tensor([[2.0]])

    _rescale_partial_gradients(model, grad_accum=4, microbatches=4)

    assert torch.equal(model.weight.grad, torch.tensor([[2.0]]))
