"""Export a native checkpoint and load it through Transformers remote code."""

from __future__ import annotations

import json

import pytest
import torch

from cogitron.data.tokenizer import CogitronTokenizer
from cogitron.hf_export import export_hf_checkpoint
from cogitron.model.gpt import GPTModel

MODEL_CFG = {
    "vocab_size": 64,
    "context_length": 16,
    "emb_dim": 32,
    "n_heads": 4,
    "n_layers": 2,
    "drop_rate": 0.1,
    "qkv_bias": False,
}


def _write_checkpoint(tmp_path, cfg=MODEL_CFG):
    model = GPTModel(cfg)
    torch.save(
        {"model_state": model.state_dict(), "model_cfg": cfg, "step": 7},
        tmp_path / "latest.pt",
    )
    return model


def _train_bpe_tokenizer(path):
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
    tokenizer.save(path)
    return tokenizer


def test_export_writes_standard_layout(tmp_path) -> None:
    _write_checkpoint(tmp_path)
    manifest = export_hf_checkpoint(tmp_path / "latest.pt", tmp_path / "hf")

    assert manifest["step"] == 7
    assert manifest["params"] == sum(p.numel() for p in GPTModel(MODEL_CFG).parameters())
    assert (tmp_path / "hf" / "model.safetensors").exists()
    assert (tmp_path / "hf" / "configuration_cogitron.py").exists()
    assert (tmp_path / "hf" / "modeling_cogitron.py").exists()

    config = json.loads((tmp_path / "hf" / "config.json").read_text(encoding="utf-8"))
    assert config["architectures"] == ["CogitronForCausalLM"]
    assert config["auto_map"]["AutoModelForCausalLM"] == "modeling_cogitron.CogitronForCausalLM"
    assert config["vocab_size"] == 64
    assert config["context_length"] == 16


def test_exported_model_matches_native_logits(tmp_path) -> None:
    native = _write_checkpoint(tmp_path)
    native.eval()
    export_hf_checkpoint(tmp_path / "latest.pt", tmp_path / "hf")

    from transformers import AutoModelForCausalLM

    exported = AutoModelForCausalLM.from_pretrained(
        tmp_path / "hf",
        trust_remote_code=True,
    )
    exported.eval()

    ids = torch.randint(0, MODEL_CFG["vocab_size"], (2, MODEL_CFG["context_length"]))
    with torch.no_grad():
        expected = native(ids)
        actual = exported(ids).logits

    assert torch.allclose(expected, actual, atol=1e-6)

    generated = exported.generate(
        input_ids=ids[:1, :4],
        max_new_tokens=4,
        do_sample=False,
    )
    assert generated.shape == (1, 8)


def test_export_rejects_mismatched_checkpoint_state_before_writing(tmp_path):
    checkpoint = tmp_path / "broken.pt"
    torch.save({"model_cfg": MODEL_CFG, "model_state": {"wrong.weight": torch.ones(1)}, "step": 1}, checkpoint)
    with pytest.raises(ValueError, match="does not match"):
        export_hf_checkpoint(checkpoint, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_export_rejects_nonfinite_checkpoint_weights(tmp_path):
    checkpoint = tmp_path / "nonfinite.pt"
    model = GPTModel(MODEL_CFG)
    state = model.state_dict()
    state["tok_emb.weight"][0, 0] = float("nan")
    torch.save({"model_cfg": MODEL_CFG, "model_state": state, "step": 1}, checkpoint)
    with pytest.raises(ValueError, match="non-finite"):
        export_hf_checkpoint(checkpoint, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_export_rejects_invalid_checkpoint_step(tmp_path):
    checkpoint = tmp_path / "bad-step.pt"
    model = GPTModel(MODEL_CFG)
    torch.save({"model_cfg": MODEL_CFG, "model_state": model.state_dict(), "step": -1}, checkpoint)
    with pytest.raises(ValueError, match="checkpoint step"):
        export_hf_checkpoint(checkpoint, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("overrides", [
    {"position_embedding": "rope", "norm_type": "rmsnorm"},
    {"qkv_bias": True},
    {"position_embedding": "rope", "norm_type": "rmsnorm", "qkv_bias": True},
])
def test_exported_architecture_variants_match_native_logits(tmp_path, overrides):
    cfg = {**MODEL_CFG, **overrides}
    native = _write_checkpoint(tmp_path, cfg)
    native.eval()
    export_hf_checkpoint(tmp_path / "latest.pt", tmp_path / "hf")

    from transformers import AutoModelForCausalLM

    exported = AutoModelForCausalLM.from_pretrained(
        tmp_path / "hf",
        trust_remote_code=True,
    )
    exported.eval()

    ids = torch.randint(0, cfg["vocab_size"], (2, cfg["context_length"]))
    with torch.no_grad():
        expected = native(ids)
        actual = exported(ids).logits

    assert set(exported.state_dict()) == set(native.state_dict())
    assert torch.allclose(expected, actual, atol=1e-6, rtol=1e-6)


def test_export_rejects_mismatched_tokenizer_vocabulary(tmp_path, monkeypatch):
    _write_checkpoint(tmp_path)
    tokenizer_dir = tmp_path / "tokenizer"
    tokenizer_dir.mkdir()

    class WrongTokenizer:
        eos_token_id = 0

        def __len__(self) -> int:
            return MODEL_CFG["vocab_size"] + 1

    import transformers

    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        lambda *args, **kwargs: WrongTokenizer(),
    )
    with pytest.raises(ValueError, match="tokenizer vocabulary size"):
        export_hf_checkpoint(tmp_path / "latest.pt", tmp_path / "hf", tokenizer_dir=tokenizer_dir)
    assert not (tmp_path / "hf").exists()


def test_export_rejects_tokenizer_eos_outside_vocabulary(tmp_path, monkeypatch):
    _write_checkpoint(tmp_path)
    tokenizer_dir = tmp_path / "tokenizer"
    tokenizer_dir.mkdir()

    class BadEosTokenizer:
        eos_token_id = MODEL_CFG["vocab_size"]

        def __len__(self) -> int:
            return MODEL_CFG["vocab_size"]

    import transformers

    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        lambda *args, **kwargs: BadEosTokenizer(),
    )
    with pytest.raises(ValueError, match="eos_token_id"):
        export_hf_checkpoint(tmp_path / "latest.pt", tmp_path / "hf", tokenizer_dir=tokenizer_dir)


def test_export_records_tokenizer_metadata(tmp_path, monkeypatch):
    _write_checkpoint(tmp_path)
    tokenizer_dir = tmp_path / "tokenizer"
    tokenizer_dir.mkdir()
    (tokenizer_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

    class GoodTokenizer:
        eos_token_id = 3

        def __len__(self) -> int:
            return MODEL_CFG["vocab_size"]

    import transformers

    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        lambda *args, **kwargs: GoodTokenizer(),
    )
    manifest = export_hf_checkpoint(
        tmp_path / "latest.pt", tmp_path / "hf", tokenizer_dir=tokenizer_dir
    )

    config = json.loads((tmp_path / "hf" / "config.json").read_text(encoding="utf-8"))
    generation = json.loads(
        (tmp_path / "hf" / "generation_config.json").read_text(encoding="utf-8")
    )
    assert config["bos_token_id"] == 3
    assert config["eos_token_id"] == 3
    assert generation["eos_token_id"] == 3
    assert manifest["tokenizer_files"] == ["tokenizer.json"]


def test_export_preserves_train_bpe_tokenizer_metadata(tmp_path):
    tokenizer = _train_bpe_tokenizer(tmp_path / "tokenizer")
    cfg = {**MODEL_CFG, "vocab_size": tokenizer.vocab_size}
    _write_checkpoint(tmp_path, cfg)

    manifest = export_hf_checkpoint(
        tmp_path / "latest.pt", tmp_path / "hf", tokenizer_dir=tmp_path / "tokenizer"
    )

    from transformers import AutoTokenizer

    loaded = AutoTokenizer.from_pretrained(tmp_path / "hf", local_files_only=True)
    config = json.loads((tmp_path / "hf" / "config.json").read_text(encoding="utf-8"))
    assert "tokenizer_config.json" in manifest["tokenizer_files"]
    assert loaded.eos_token == "<|endoftext|>"
    assert loaded.eos_token_id == tokenizer.eos_token_id
    assert len(loaded) == tokenizer.vocab_size
    assert config["eos_token_id"] == tokenizer.eos_token_id
    assert config["bos_token_id"] == tokenizer.eos_token_id


def test_export_synthesizes_config_for_legacy_train_bpe_tokenizer(tmp_path):
    tokenizer = _train_bpe_tokenizer(tmp_path / "tokenizer")
    (tmp_path / "tokenizer" / "tokenizer_config.json").unlink()
    cfg = {**MODEL_CFG, "vocab_size": tokenizer.vocab_size}
    _write_checkpoint(tmp_path, cfg)

    manifest = export_hf_checkpoint(
        tmp_path / "latest.pt", tmp_path / "hf", tokenizer_dir=tmp_path / "tokenizer"
    )

    from transformers import AutoTokenizer

    loaded = AutoTokenizer.from_pretrained(tmp_path / "hf", local_files_only=True)
    config = json.loads((tmp_path / "hf" / "config.json").read_text(encoding="utf-8"))
    assert "tokenizer_config.json" in manifest["tokenizer_files"]
    assert loaded.eos_token_id == tokenizer.eos_token_id
    assert config["eos_token_id"] == tokenizer.eos_token_id


def test_export_rejects_mismatched_legacy_train_bpe_vocabulary(tmp_path):
    tokenizer = _train_bpe_tokenizer(tmp_path / "tokenizer")
    (tmp_path / "tokenizer" / "tokenizer_config.json").unlink()
    cfg = {**MODEL_CFG, "vocab_size": tokenizer.vocab_size + 1}
    _write_checkpoint(tmp_path, cfg)

    with pytest.raises(ValueError, match="tokenizer vocabulary size"):
        export_hf_checkpoint(
            tmp_path / "latest.pt", tmp_path / "hf", tokenizer_dir=tmp_path / "tokenizer"
        )
    assert not (tmp_path / "hf").exists()


def test_exported_model_rejects_padded_attention_masks(tmp_path):
    _write_checkpoint(tmp_path)
    export_hf_checkpoint(tmp_path / "latest.pt", tmp_path / "hf")

    from transformers import AutoModelForCausalLM

    exported = AutoModelForCausalLM.from_pretrained(
        tmp_path / "hf",
        trust_remote_code=True,
    )
    input_ids = torch.randint(0, MODEL_CFG["vocab_size"], (1, 4))
    attention_mask = torch.ones_like(input_ids)
    attention_mask[0, 0] = 0
    with pytest.raises(ValueError, match="padded attention masks"):
        exported(input_ids, attention_mask=attention_mask)
