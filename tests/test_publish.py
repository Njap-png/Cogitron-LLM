"""Model card rendering for Hugging Face publishing."""

from __future__ import annotations

from cogitron.publish import build_model_card

SIDECAR = {
    "step": 440,
    "model_cfg": {
        "vocab_size": 50257,
        "context_length": 64,
        "emb_dim": 128,
        "n_heads": 4,
        "n_layers": 2,
    },
    "params": {"total": 13_270_016},
}


def test_model_card_contains_checkpoint_facts() -> None:
    card = build_model_card(
        SIDECAR,
        {"step": 440, "val_loss": 0.003111, "train_loss": 0.009547},
        "user/Cogitron-LLM",
    )
    assert card.startswith("---\n")
    assert "library_name: transformers" in card
    assert "pipeline_tag: text-generation" in card
    assert "| Step | 440 |" in card
    assert "13,270,016" in card
    assert "2 layers · 128 dim · 4 heads · context 64" in card
    assert "0.003111" in card
    assert "AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=True)" in card
    assert "https://huggingface.co/user/Cogitron-LLM" in card


def test_model_card_adds_dataset_metadata() -> None:
    card = build_model_card(SIDECAR, {}, "user/Cogitron-LLM", dataset="roneneldan/TinyStories")
    assert "datasets:\n- roneneldan/TinyStories" in card
    assert "roneneldan/TinyStories" in card


def test_model_card_handles_missing_metrics() -> None:
    card = build_model_card(SIDECAR, {}, None)
    assert "| Validation loss | — |" in card


def test_publish_checkpoint_exports_and_commits_without_network(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import huggingface_hub
    import cogitron.hf_export as hf_export
    from cogitron.publish import publish_checkpoint

    checkpoint = tmp_path / "latest.pt"
    checkpoint.write_bytes(b"checkpoint")
    checkpoint.with_suffix(".json").write_text(
        '{"step": 12, "model_cfg": {"vocab_size": 8}, "params": {"total": 10}}',
        encoding="utf-8",
    )
    checkpoint.with_suffix(".yaml").write_text("step: 12\n", encoding="utf-8")
    (tmp_path / "metrics.jsonl").write_text('{"step": 12, "val_loss": 1.25}\n', encoding="utf-8")

    def fake_export(checkpoint_path, output_dir, tokenizer_dir=None):
        from pathlib import Path
        output = Path(output_dir)
        (output / "model.safetensors").write_bytes(b"weights")
        return {"files": ["model.safetensors", "README.md"], "params": 10, "weights_bytes": 7}

    monkeypatch.setattr(hf_export, "export_hf_checkpoint", fake_export)

    calls = {}

    class FakeApi:
        def __init__(self, token=None):
            calls["token"] = token

        def create_repo(self, **kwargs):
            calls["repo"] = kwargs

        def create_commit(self, **kwargs):
            calls["commit"] = kwargs
            return SimpleNamespace(oid="abc123456789")

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)

    result = publish_checkpoint(
        checkpoint,
        "test-user/cogitron-test",
        private=True,
        token="test-token",
        dataset="test-user/tiny-corpus",
    )

    assert calls["token"] == "test-token"
    assert calls["repo"] == {
        "repo_id": "test-user/cogitron-test",
        "repo_type": "model",
        "private": True,
        "exist_ok": True,
    }
    assert calls["commit"]["repo_id"] == "test-user/cogitron-test"
    assert calls["commit"]["repo_type"] == "model"
    assert calls["commit"]["commit_message"] == "Publish checkpoint step 12"
    uploaded = {operation.path_in_repo for operation in calls["commit"]["operations"]}
    assert {"model.safetensors", "latest.pt", "latest.json", "latest.yaml", "metrics.jsonl", "README.md"} <= uploaded
    assert result["commit"] == "abc123456789"
    assert result["step"] == 12
    assert result["params"] == 10
