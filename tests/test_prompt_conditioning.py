import pytest
import torch

from cogitron.train.seq2seq_supervised import prompt_conditioning_margin_loss


def test_prompt_conditioning_margin_loss_zero_when_correct_pair_wins():
    correct = torch.tensor(1.0, requires_grad=True)
    shuffled = torch.tensor(1.5, requires_grad=True)
    loss = prompt_conditioning_margin_loss(correct, shuffled, margin=0.2)
    assert loss.item() == pytest.approx(0.0)


def test_prompt_conditioning_margin_loss_penalizes_weak_conditioning():
    correct = torch.tensor(1.4, requires_grad=True)
    shuffled = torch.tensor(1.5, requires_grad=True)
    loss = prompt_conditioning_margin_loss(correct, shuffled, margin=0.2)
    assert loss.item() == pytest.approx(0.1, abs=1e-6)
    loss.backward()
    assert correct.grad.item() == pytest.approx(1.0)
    assert shuffled.grad.item() == pytest.approx(-1.0)


def test_prompt_conditioning_margin_rejects_negative_margin():
    with pytest.raises(ValueError, match="non-negative"):
        prompt_conditioning_margin_loss(torch.tensor(1.0), torch.tensor(2.0), -0.1)
