from cogitron.data.dataset import CausalLMDataset
from cogitron.data.tokenizer import CogitronTokenizer


class TinyTokenizer:
    eos_token_id = 99
    vocab_size = 100
    backend = "fake"

    def encode(self, text, max_length=None):
        return [int(part) for part in text.split()]


def test_causal_dataset_shifts_targets_and_appends_document_eos():
    tokenizer = TinyTokenizer()
    dataset = CausalLMDataset(["1 2 3 4"], tokenizer, max_length=4, stride=4)
    assert len(dataset) == 1
    sample = dataset[0]
    assert sample["input_ids"].tolist() == [1, 2, 3, 4]
    assert sample["labels"].tolist() == [2, 3, 4, 99]


def test_causal_dataset_masks_padding_not_real_eos_target():
    tokenizer = TinyTokenizer()
    dataset = CausalLMDataset(["7 8"], tokenizer, max_length=4, stride=4)
    sample = dataset[0]
    assert sample["input_ids"].tolist() == [7, 8, 99, 99]
    assert sample["labels"].tolist() == [8, 99, -100, -100]


def test_causal_dataset_documents_are_terminated_independently():
    tokenizer = TinyTokenizer()
    dataset = CausalLMDataset(["1 2", "3 4"], tokenizer, max_length=8, stride=8)
    # Each document becomes its own window, and its final real target is EOS.
    assert len(dataset) == 2
    assert dataset[0]["labels"].tolist()[:2] == [2, 99]
    assert dataset[1]["labels"].tolist()[:2] == [4, 99]
