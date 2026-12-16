"""Checkpoint and tokenizer contract checks for the generation entry points."""

from __future__ import annotations

import pytest
import torch

from cogitron.generate import (
    _load_checkpoint_model,
    _load_tokenizer,
    generate_from_checkpoint,
)
from cogitron.model.gpt import GPTModel

CFG = {
    "vocab_size": 8,
    "context_length": 8,
    "emb_dim": 8,
    "n_heads": 2,
    "n_layers": 1,
    "drop_rate": 0.0,
}


class StubTokenizer:
    vocab_size = 8
    eos_token_id = None

    def encode(self, text: str, max_length: int | None = None) -> list[int]:
        return [0, 1][:max_length]

    def decode(self, token_ids: list[int]) -> str:
        return " ".join(str(token) for token in token_ids)


def test_checkpoint_loader_rejects_corrupt_and_incomplete_payloads(tmp_path):
    corrupt = tmp_path / "corrupt.pt"
    corrupt.write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError, match="could not read checkpoint"):
        _load_checkpoint_model(corrupt, torch.device("cpu"))

    incomplete = tmp_path / "incomplete.pt"
    torch.save({"model_cfg": CFG}, incomplete)
    with pytest.raises(ValueError, match="missing model_cfg or model_state"):
        _load_checkpoint_model(incomplete, torch.device("cpu"))

    mismatch = tmp_path / "mismatch.pt"
    torch.save({"model_cfg": CFG, "model_state": {"tok_emb.weight": torch.ones(2, 2)}}, mismatch)
    with pytest.raises(ValueError, match="does not match"):
        _load_checkpoint_model(mismatch, torch.device("cpu"))


def test_tokenizer_vocabulary_must_match_model(tmp_path, monkeypatch):
    class WrongTokenizer(StubTokenizer):
        vocab_size = 9

    monkeypatch.setattr(
        "cogitron.generate.CogitronTokenizer.load",
        lambda _path: WrongTokenizer(),
    )
    with pytest.raises(ValueError, match="does not match"):
        _load_tokenizer(tmp_path, GPTModel(CFG))


def test_generate_from_checkpoint_roundtrips_valid_checkpoint(tmp_path, monkeypatch):
    model = GPTModel(CFG)
    torch.save(
        {"model_cfg": CFG, "model_state": model.state_dict(), "step": 3},
        tmp_path / "latest.pt",
    )
    monkeypatch.setattr(
        "cogitron.generate.CogitronTokenizer.load",
        lambda _path: StubTokenizer(),
    )

    text = generate_from_checkpoint(
        tmp_path / "latest.pt",
        "hello",
        tokenizer_dir=tmp_path,
        max_new_tokens=2,
        temperature=0,
        top_k=None,
    )

    # The prompt encodes to two tokens and two more are generated.
    assert len(text.split()) == 4
