"""Export a native checkpoint and load it through Transformers remote code."""

from __future__ import annotations

import json

import torch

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


def _write_checkpoint(tmp_path):
    model = GPTModel(MODEL_CFG)
    torch.save(
        {"model_state": model.state_dict(), "model_cfg": MODEL_CFG, "step": 7},
        tmp_path / "latest.pt",
    )
    return model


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
