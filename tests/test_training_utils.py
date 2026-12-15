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


from cogitron.utils import get_lr


def test_cosine_schedule_warms_up_and_reaches_minimum():
    assert get_lr(0, max_steps=10, warmup_steps=2, lr=1.0) == pytest.approx(0.5)
    assert get_lr(9, max_steps=10, warmup_steps=2, lr=1.0) == pytest.approx(0.1)


def test_linear_schedule_reaches_configured_minimum():
    assert get_lr(9, max_steps=10, warmup_steps=0, lr=1.0,
                  schedule="linear", min_lr_ratio=0.2) == pytest.approx(0.2)


def test_constant_schedule_stays_at_peak_after_warmup():
    assert get_lr(8, max_steps=10, warmup_steps=2, lr=0.5,
                  schedule="constant") == pytest.approx(0.5)


def test_learning_rate_schedule_rejects_invalid_options():
    with pytest.raises(ValueError, match="lr_schedule"):
        get_lr(0, max_steps=10, warmup_steps=0, lr=1.0, schedule="exponential")
    with pytest.raises(ValueError, match="min_lr_ratio"):
        get_lr(0, max_steps=10, warmup_steps=0, lr=1.0, min_lr_ratio=1.5)
