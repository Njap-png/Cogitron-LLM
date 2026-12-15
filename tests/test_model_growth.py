"""Fast invariants for the self-growing model."""

from __future__ import annotations

import torch

from cogitron.data.ingest import normalize_source
from cogitron.model.gpt import GPTModel
from cogitron.model.params import estimate_parameters
from cogitron.train.grow import grow_state_dict
from cogitron.train.pretrain import checkpoint_step
from cogitron.utils import count_parameters

BASE = {
    "vocab_size": 96,
    "context_length": 16,
    "emb_dim": 32,
    "n_heads": 4,
    "n_layers": 2,
    "drop_rate": 0.0,
    "qkv_bias": False,
}


def test_estimate_parameters_matches_model() -> None:
    model = GPTModel(BASE)
    assert estimate_parameters(BASE) == count_parameters(model)


def test_growth_widens_deepens_and_extend_vocab() -> None:
    grown = {
        **BASE,
        "vocab_size": 128,
        "context_length": 24,
        "emb_dim": 48,
        "n_layers": 3,
    }
    model = GPTModel(BASE)
    state = grow_state_dict(model.state_dict(), BASE, grown)
    bigger = GPTModel(grown)
    bigger.load_state_dict(state)
    assert count_parameters(bigger) == estimate_parameters(grown)

    # Old knowledge is transplanted, not re-initialised.
    assert torch.allclose(bigger.tok_emb.weight[:96, :32], model.tok_emb.weight)
    assert torch.allclose(bigger.out_head.weight[:96, :32], model.out_head.weight)
    assert torch.allclose(
        bigger.trf_blocks[2].ff.layers[0].weight[:128, :32],
        model.trf_blocks[1].ff.layers[0].weight,
    )


def test_growth_rejects_vocabulary_shrink() -> None:
    model = GPTModel(BASE)
    try:
        grow_state_dict(model.state_dict(), BASE, {**BASE, "vocab_size": 32})
    except ValueError:
        return
    raise AssertionError("vocabulary shrink should be rejected")


def test_checkpoint_step_reads_saved_step(tmp_path) -> None:
    model = GPTModel(BASE)
    path = tmp_path / "latest.pt"
    torch.save({"model_state": model.state_dict(), "model_cfg": BASE, "step": 42}, path)
    assert checkpoint_step(path) == 42
    assert checkpoint_step(tmp_path / "missing.pt") == 0
    assert checkpoint_step(None) == 0


def test_effective_resume_prefers_explicit_then_latest(tmp_path) -> None:
    from cogitron.train.pretrain import effective_resume

    train = {"output_dir": str(tmp_path)}
    assert effective_resume(train) is None
    (tmp_path / "latest.pt").write_bytes(b"ckpt")
    assert effective_resume(train) == str(tmp_path / "latest.pt")
    explicit = tmp_path / "grown.pt"
    assert effective_resume({**train, "resume": str(explicit)}) == str(explicit)


def test_normalize_source_variants() -> None:
    assert (
        normalize_source("https://huggingface.co/datasets/roneneldan/TinyStories")
        == "hf://roneneldan/TinyStories"
    )
    assert normalize_source("hf.co/datasets/wikitext?row=1") == "hf://wikitext"
    assert normalize_source("hf:openai/gsm8k:main") == "hf://openai/gsm8k:main"
    assert normalize_source("https://example.com/data/alice.txt").endswith("alice.txt")
