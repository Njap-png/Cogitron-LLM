from __future__ import annotations

import pytest

from cogitron.data.tokenizer import CogitronTokenizer


class FakeHFTokenizer:
    truncation_side = "right"

    def encode(self, text, *, add_special_tokens, truncation=False, max_length=None):
        assert add_special_tokens is False
        ids = list(range(10))
        if truncation and max_length is not None:
            return ids[-max_length:] if self.truncation_side == "left" else ids[:max_length]
        return ids


def test_encode_truncates_to_context_from_left():
    inner = FakeHFTokenizer()
    tokenizer = CogitronTokenizer("hf", inner)
    assert tokenizer.encode("long prompt", max_length=4) == [6, 7, 8, 9]
    assert inner.truncation_side == "right"


def test_encode_without_max_length_preserves_full_training_text():
    tokenizer = CogitronTokenizer("hf", FakeHFTokenizer())
    assert tokenizer.encode("training document") == list(range(10))


class NoMutationTokenizer(FakeHFTokenizer):
    @property
    def truncation_side(self):
        return "right"

    @truncation_side.setter
    def truncation_side(self, value):
        raise AssertionError("encode must not mutate truncation_side")


def test_encode_does_not_mutate_the_shared_tokenizer():
    tokenizer = CogitronTokenizer("hf", NoMutationTokenizer())

    assert tokenizer.encode("long prompt", max_length=4) == [6, 7, 8, 9]


@pytest.mark.parametrize("max_length", [0, -1])
def test_encode_rejects_nonpositive_max_length(max_length):
    tokenizer = CogitronTokenizer("hf", FakeHFTokenizer())

    with pytest.raises(ValueError, match="max_length"):
        tokenizer.encode("prompt", max_length=max_length)
