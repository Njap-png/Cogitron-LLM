import pytest
import torch

from cogitron.data.dataset import CausalLMDataset


class TinyTokenizer:
    eos_token_id = 9

    def encode(self, text):
        return [1, 2]


def test_causal_dataset_masks_padded_targets():
    dataset = CausalLMDataset(["tiny"], TinyTokenizer(), max_length=4)

    sample = dataset[0]
    assert sample["input_ids"].tolist() == [1, 2, 9, 9]
    assert sample["labels"].tolist() == [2, 9, -100, -100]
    assert torch.count_nonzero(sample["labels"] == -100).item() == 2


def test_full_length_targets_are_not_masked():
    dataset = CausalLMDataset(["tiny"], TinyTokenizer(), max_length=2)

    assert dataset[0]["labels"].tolist() == [2, 9]


@pytest.mark.parametrize("kwargs", [
    {"max_length": 0},
    {"max_length": 4, "stride": 0},
    {"max_length": 4, "stride": -1},
])
def test_dataset_rejects_invalid_window_settings(kwargs):
    with pytest.raises(ValueError, match="at least 1"):
        CausalLMDataset(["tiny"], TinyTokenizer(), **kwargs)
