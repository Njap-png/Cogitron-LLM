import pytest
import torch

from cogitron.train.seq2seq_supervised import task_family_balanced_loss


def test_balanced_loss_gives_equal_family_weight_after_within_family_mean():
    # Family A has two rows; family B has one. Their losses are 1 and 3.
    logits = torch.tensor([
        [[1.0, 0.0]], [[1.0, 0.0]], [[0.0, 1.0]],
    ])
    labels = torch.tensor([[0], [0], [0]])
    loss = task_family_balanced_loss(
        logits, labels, ["common", "common", "rare"],
        {"common": 1.0, "rare": 1.0},
    )
    expected = (torch.nn.functional.cross_entropy(logits[:2].reshape(-1, 2), labels[:2].reshape(-1))
                + torch.nn.functional.cross_entropy(logits[2:].reshape(-1, 2), labels[2:].reshape(-1))) / 2
    assert loss.item() == pytest.approx(expected.item(), abs=1e-6)


def test_balanced_loss_uses_conservative_rare_family_weight():
    logits = torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]]])
    labels = torch.tensor([[0], [0]])
    equal = task_family_balanced_loss(logits, labels, ["common", "rare"], {"common": 1.0, "rare": 1.0})
    rare_up = task_family_balanced_loss(logits, labels, ["common", "rare"], {"common": 1.0, "rare": 3.0})
    assert rare_up > equal


def test_balanced_loss_rejects_invalid_weights_and_family_count():
    logits = torch.zeros(2, 1, 3)
    labels = torch.tensor([[0], [1]])
    with pytest.raises(ValueError, match="positive"):
        task_family_balanced_loss(logits, labels, ["a", "b"], {"a": 0.0, "b": 1.0})
    with pytest.raises(ValueError, match="one name"):
        task_family_balanced_loss(logits, labels, ["a"], {"a": 1.0})
