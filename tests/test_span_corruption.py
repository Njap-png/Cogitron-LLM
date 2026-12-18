import pytest
import torch

from cogitron.data.span_corruption import SpanCorruptionCollator, TokenSequenceDataset


def make_collator(**updates):
    settings = {
        "sentinel_token_ids": [90, 91, 92, 93, 94, 95],
        "eos_token_id": 2,
        "pad_token_id": 0,
        "decoder_start_token_id": 0,
        "noise_density": 0.4,
        "mean_noise_span_length": 2.0,
        "max_source_length": 32,
        "max_target_length": 32,
        "vocab_size": 100,
    }
    settings.update(updates)
    return SpanCorruptionCollator(**settings)


def test_collator_shapes_masks_and_shift():
    torch.manual_seed(4)
    batch = make_collator()([{"input_ids": list(range(10, 20))},
                             {"input_ids": list(range(20, 28))}])
    assert batch["input_ids"].shape[0] == 2
    assert batch["decoder_input_ids"].shape == batch["labels"].shape
    assert batch["attention_mask"].dtype == torch.bool
    assert batch["decoder_attention_mask"].dtype == torch.bool
    assert torch.all(batch["labels"][~batch["decoder_attention_mask"]] == -100)
    assert torch.all(batch["decoder_input_ids"][:, 0] == 0)
    for row in range(2):
        valid = batch["labels"][row] != -100
        expected = batch["labels"][row, valid]
        shifted = batch["decoder_input_ids"][row, :len(expected)]
        assert shifted[0].item() == 0
        if len(expected) > 1:
            assert torch.equal(shifted[1:], expected[:-1])


def test_removed_spans_are_represented_by_sentinels():
    torch.manual_seed(12)
    batch = make_collator(noise_density=0.5, mean_noise_span_length=1.0)(
        [{"input_ids": list(range(10, 22))}]
    )
    source = batch["input_ids"][0][batch["attention_mask"][0]].tolist()
    target = batch["labels"][0][batch["labels"][0] != -100].tolist()
    source_sentinels = [token for token in source if token >= 90]
    target_sentinels = [token for token in target if token >= 90]
    assert source_sentinels
    assert source_sentinels == target_sentinels
    assert target[-1] == 2


def test_collator_is_reproducible_with_generator():
    a = make_collator(generator=torch.Generator().manual_seed(55))
    b = make_collator(generator=torch.Generator().manual_seed(55))
    sample = [{"input_ids": list(range(10, 25))}]
    out_a, out_b = a(sample), b(sample)
    for key in out_a:
        assert torch.equal(out_a[key], out_b[key])


@pytest.mark.parametrize("kwargs, message", [
    ({"noise_density": 0.0}, "noise_density"),
    ({"mean_noise_span_length": 0}, "mean_noise_span_length"),
    ({"sentinel_token_ids": [4, 4]}, "unique"),
    ({"sentinel_token_ids": [101], "vocab_size": 100}, "outside vocab_size"),
    ({"max_source_length": 1}, "at least 2"),
])
def test_invalid_collator_settings(kwargs, message):
    with pytest.raises(ValueError, match=message):
        make_collator(**kwargs)


def test_token_sequence_dataset_skips_too_short_examples():
    dataset = TokenSequenceDataset([[1], [1, 2, 3]])
    assert len(dataset) == 1
    assert dataset[0]["input_ids"].tolist() == [1, 2, 3]

def test_corruption_reconstructs_original_sequence():
    raw = list(range(10, 42))
    sentinels = [90, 91, 92, 93, 94, 95]
    collator = make_collator(
        sentinel_token_ids=sentinels,
        noise_density=0.35,
        mean_noise_span_length=2.0,
        max_source_length=64,
        max_target_length=64,
        generator=torch.Generator().manual_seed(1234),
    )
    source, target = collator._corrupt(raw)

    removed_spans = {}
    cursor = 0
    while cursor < len(target) and target[cursor] != 2:
        sentinel = target[cursor]
        cursor += 1
        span = []
        while cursor < len(target) and target[cursor] not in sentinels and target[cursor] != 2:
            span.append(target[cursor])
            cursor += 1
        removed_spans[sentinel] = span

    reconstructed = []
    for token in source:
        if token in removed_spans:
            reconstructed.extend(removed_spans[token])
        else:
            reconstructed.append(token)

    assert reconstructed == raw
    assert target[-1] == 2
    assert list(removed_spans) == [token for token in target if token in sentinels]
