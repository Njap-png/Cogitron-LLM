"""Model card rendering for Hugging Face publishing."""

from __future__ import annotations

import pytest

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
    card_operation = next(
        operation for operation in calls["commit"]["operations"] if operation.path_in_repo == "README.md"
    )
    card = card_operation.path_or_fileobj.decode("utf-8")
    assert "datasets:\n- test-user/tiny-corpus" in card
    assert "https://huggingface.co/test-user/cogitron-test" in card
    assert result["url"] == "https://huggingface.co/test-user/cogitron-test"
    assert set(result["files"]) == uploaded


def _write_checkpoint_files(tmp_path):
    checkpoint = tmp_path / "latest.pt"
    checkpoint.write_bytes(b"checkpoint")
    checkpoint.with_suffix(".json").write_text('{"step": 3}', encoding="utf-8")
    return checkpoint


def _fake_export(monkeypatch, calls, *, error=None):
    import cogitron.hf_export as hf_export

    def export(checkpoint_path, output_dir, tokenizer_dir=None):
        from pathlib import Path

        calls["export_dir"] = Path(output_dir)
        calls["tokenizer_dir"] = tokenizer_dir
        if error is not None:
            raise error
        (Path(output_dir) / "model.safetensors").write_bytes(b"weights")
        return {"files": ["model.safetensors", "README.md"], "params": 10, "weights_bytes": 7}

    monkeypatch.setattr(hf_export, "export_hf_checkpoint", export)


def test_publish_rejects_missing_checkpoint_without_network(tmp_path, monkeypatch):
    import huggingface_hub

    from cogitron.publish import publish_checkpoint

    class UnreachableApi:
        def __init__(self, *args, **kwargs):
            raise AssertionError("the Hub must not be contacted for an invalid checkpoint")

    monkeypatch.setattr(huggingface_hub, "HfApi", UnreachableApi)

    with pytest.raises(FileNotFoundError, match="checkpoint not found"):
        publish_checkpoint(tmp_path / "missing.pt", "user/model")


@pytest.mark.parametrize(
    "repo_id",
    ["plain-name", "owner/", "/model", "owner/model/extra", "owner/my model", "owner/model.git", "owner/.."],
)
def test_publish_rejects_malformed_repo_ids(tmp_path, repo_id):
    from cogitron.publish import publish_checkpoint

    checkpoint = _write_checkpoint_files(tmp_path)
    with pytest.raises(ValueError, match="user/Cogitron-LLM"):
        publish_checkpoint(checkpoint, repo_id)


def test_publish_does_not_contact_hub_when_export_fails(tmp_path, monkeypatch):
    import huggingface_hub

    from cogitron.publish import publish_checkpoint

    checkpoint = _write_checkpoint_files(tmp_path)
    calls: dict = {}
    _fake_export(monkeypatch, calls, error=ValueError("checkpoint model_state does not match model_cfg"))

    class UnreachableApi:
        def __init__(self, *args, **kwargs):
            raise AssertionError("the Hub must not be contacted when export validation fails")

    monkeypatch.setattr(huggingface_hub, "HfApi", UnreachableApi)

    with pytest.raises(ValueError, match="does not match"):
        publish_checkpoint(checkpoint, "user/model")
    assert calls["export_dir"].exists() is False


def test_publish_propagates_repository_creation_failure(tmp_path, monkeypatch):
    import huggingface_hub

    from cogitron.publish import publish_checkpoint

    checkpoint = _write_checkpoint_files(tmp_path)
    calls: dict = {"commits": 0}
    _fake_export(monkeypatch, calls)

    class FailingApi:
        def __init__(self, token=None):
            calls["token"] = token

        def create_repo(self, **kwargs):
            calls["repo"] = kwargs
            raise RuntimeError("authentication failed")

        def create_commit(self, **kwargs):
            calls["commits"] += 1

    monkeypatch.setattr(huggingface_hub, "HfApi", FailingApi)
    logs: list[str] = []

    with pytest.raises(RuntimeError, match="authentication failed"):
        publish_checkpoint(checkpoint, "user/model", private=True, token="secret", log=logs.append)

    assert calls["repo"]["private"] is True
    assert calls["commits"] == 0
    assert any("publishing" in line for line in logs)
    assert not any(line.startswith("published") for line in logs)
    assert calls["export_dir"].exists() is False


def test_publish_propagates_commit_failure(tmp_path, monkeypatch):
    import huggingface_hub

    from cogitron.publish import publish_checkpoint

    checkpoint = _write_checkpoint_files(tmp_path)
    calls: dict = {}
    _fake_export(monkeypatch, calls)

    class FailingApi:
        def __init__(self, token=None):
            pass

        def create_repo(self, **kwargs):
            calls["repo"] = kwargs

        def create_commit(self, **kwargs):
            calls["commit"] = kwargs
            raise RuntimeError("upload rejected")

    monkeypatch.setattr(huggingface_hub, "HfApi", FailingApi)
    logs: list[str] = []

    with pytest.raises(RuntimeError, match="upload rejected"):
        publish_checkpoint(checkpoint, "user/model", log=logs.append)

    assert calls["commit"]["commit_message"] == "Publish checkpoint step 3"
    assert not any(line.startswith("published") for line in logs)


def test_publish_real_export_rejects_missing_tokenizer_before_upload(tmp_path, monkeypatch):
    import torch
    import huggingface_hub

    from cogitron.model.gpt import GPTModel
    from cogitron.publish import publish_checkpoint

    model_cfg = {
        "vocab_size": 32,
        "context_length": 8,
        "emb_dim": 16,
        "n_heads": 2,
        "n_layers": 1,
        "drop_rate": 0.0,
        "qkv_bias": False,
    }
    checkpoint = tmp_path / "latest.pt"
    torch.save({"model_cfg": model_cfg, "model_state": GPTModel(model_cfg).state_dict(), "step": 1}, checkpoint)

    class UnreachableApi:
        def __init__(self, *args, **kwargs):
            raise AssertionError("the Hub must not be contacted when the tokenizer is missing")

    monkeypatch.setattr(huggingface_hub, "HfApi", UnreachableApi)

    with pytest.raises(FileNotFoundError, match="tokenizer directory not found"):
        publish_checkpoint(checkpoint, "user/model", tokenizer_dir=tmp_path / "missing-tokenizer")



@pytest.mark.parametrize(
    "repo_id",
    [
        "owner/name--invalid",
        "owner/name..invalid",
        "owner/name-",
        "owner/name.",
        "owner/name:tag",
    ],
)
def test_publish_rejects_malformed_hub_repository_ids(tmp_path, repo_id):
    from cogitron.publish import publish_checkpoint

    checkpoint = tmp_path / "latest.pt"
    checkpoint.write_bytes(b"checkpoint")
    with pytest.raises(ValueError, match="user/Cogitron-LLM"):
        publish_checkpoint(checkpoint, repo_id)


def test_model_card_escapes_dataset_markdown_table_content():
    card = build_model_card(
        SIDECAR,
        {},
        "user/Cogitron-LLM",
        dataset="owner/data|Injected cell",
    )
    assert "| Training data | owner/data\\|Injected cell |" in card



def test_checkpoint_metadata_readers_ignore_malformed_json(tmp_path):
    from cogitron.publish import _read_json, _read_latest_metric

    sidecar = tmp_path / "latest.json"
    sidecar.write_text("[]", encoding="utf-8")
    assert _read_json(sidecar) == {}

    metrics = tmp_path / "metrics.jsonl"
    metrics.write_text(
        '{"val_loss": 1.25}\n[1, 2, 3]\nnot-json\n',
        encoding="utf-8",
    )
    assert _read_latest_metric(metrics) == {"val_loss": 1.25}


def test_model_card_handles_non_mapping_metadata():
    card = build_model_card([], [], "user/Cogitron-LLM")
    assert "# Cogitron" in card
    assert "| Parameters | ? |" in card
