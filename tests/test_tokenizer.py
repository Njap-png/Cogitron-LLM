from __future__ import annotations

import json

import pytest

from cogitron.data.tokenizer import CogitronTokenizer


class FakeHFTokenizer:
    truncation_side = "right"

    def __init__(self):
        self.extra = {}
        self.eos_token_id = 9
        self.pad_token = None
        self.pad_token_id = None

    def encode(self, text, *, add_special_tokens, truncation=False, max_length=None):
        assert add_special_tokens is False
        ids = list(range(10))
        if truncation and max_length is not None:
            return ids[-max_length:] if self.truncation_side == "left" else ids[:max_length]
        return ids

    def add_special_tokens(self, payload):
        if "pad_token" in payload:
            token = payload["pad_token"]
            if token not in self.extra:
                self.extra[token] = 10 + len(self.extra)
            self.pad_token = token
            self.pad_token_id = self.extra[token]
        for token in payload.get("additional_special_tokens", []):
            if token not in self.extra:
                self.extra[token] = 10 + len(self.extra)

    def convert_tokens_to_ids(self, token):
        return self.extra.get(token)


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


def test_register_special_tokens_returns_stable_ids():
    inner = FakeHFTokenizer()
    tokenizer = CogitronTokenizer("hf", inner)
    ids = tokenizer.add_special_tokens(["<extra_id_0>", "<extra_id_1>"])
    assert ids == [10, 11]
    assert tokenizer.add_special_tokens(["<extra_id_0>", "<extra_id_1>"]) == ids


def test_train_bpe_save_writes_huggingface_tokenizer_config(tmp_path):
    tokenizer = CogitronTokenizer.from_config(
        {
            "backend": "train_bpe",
            "train_vocab_size": 64,
            "min_frequency": 2,
            "special_tokens": ["<|endoftext|>"],
        },
        texts=[
            "hello world this is a tiny corpus " * 20,
            "the quick brown fox jumps over the lazy dog " * 20,
            "alpha beta gamma delta epsilon zeta " * 20,
        ],
    )
    pad_id = tokenizer.ensure_pad_token()
    assert pad_id != tokenizer.eos_token_id
    tokenizer.save(tmp_path)

    from transformers import AutoTokenizer

    config = json.loads((tmp_path / "tokenizer_config.json").read_text(encoding="utf-8"))
    loaded = AutoTokenizer.from_pretrained(tmp_path, local_files_only=True)
    assert config["tokenizer_class"] == "PreTrainedTokenizerFast"
    assert loaded.eos_token == "<|endoftext|>"
    assert loaded.eos_token_id == tokenizer.eos_token_id
    assert len(loaded) == tokenizer.vocab_size
    reloaded = CogitronTokenizer.load(tmp_path)
    assert reloaded.encode("hello world") == tokenizer.encode("hello world")
    assert reloaded.pad_token_id == pad_id


def test_pad_token_is_distinct_from_eos():
    inner = FakeHFTokenizer()
    tokenizer = CogitronTokenizer("hf", inner)
    pad_id = tokenizer.ensure_pad_token()
    assert pad_id != tokenizer.eos_token_id
    assert tokenizer.pad_token_id == pad_id

    assert tokenizer.pad_token == "<|pad|>"



def test_train_bpe_round_trips_unicode_and_rare_bytes():
    tokenizer = CogitronTokenizer.from_config(
        {
            "backend": "train_bpe",
            "train_vocab_size": 512,
            "min_frequency": 2,
            "special_tokens": ["<|endoftext|>"],
        },
        texts=["hello world " * 20, "café 東京 العربية हिन्दी " * 10],
    )
    samples = ["naïve café — 東京 — العربية — हिन्दी", "rareword𐍈🧠"]
    for sample in samples:
        assert tokenizer.decode(tokenizer.encode(sample)) == sample
