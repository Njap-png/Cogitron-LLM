import pytest
import torch
import torch.nn.functional as F

from cogitron.train.seq2seq_supervised import example_balanced_loss


def test_example_balanced_loss_averages_sequences_not_all_tokens():
    logits = torch.tensor([
        [[2.0, 0.0], [2.0, 0.0], [2.0, 0.0]],
        [[0.0, 2.0], [0.0, 2.0], [0.0, 2.0]],
    ], requires_grad=True)
    labels = torch.tensor([[0, 0, 0], [0, -100, -100]])
    per_example = torch.stack([
        F.cross_entropy(logits[0], labels[0]),
        F.cross_entropy(logits[1, :1], labels[1, :1]),
    ]).mean()
    actual = example_balanced_loss(logits, labels)
    assert actual.item() == pytest.approx(per_example.item(), abs=1e-6)
    actual.backward()
    assert torch.isfinite(logits.grad).all()


def test_example_balanced_loss_rejects_empty_response():
    logits = torch.zeros(2, 2, 3)
    labels = torch.tensor([[0, -100], [-100, -100]])
    with pytest.raises(ValueError, match="at least one"):
        example_balanced_loss(logits, labels)


def test_example_balanced_loss_rejects_shape_mismatch():
    logits = torch.zeros(2, 2, 3)
    labels = torch.zeros(2, 3, dtype=torch.long)
    with pytest.raises(ValueError, match="shape"):
        example_balanced_loss(logits, labels)
