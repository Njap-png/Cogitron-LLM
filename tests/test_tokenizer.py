from __future__ import annotations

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
