from __future__ import annotations

import json

from click.testing import CliRunner

from cogitron.cli import main


def test_cli_help_lists_primary_workflows():
    result = CliRunner().invoke(main, ["--help"])

    assert result.exit_code == 0
    assert "ingest" in result.output
    assert "data-audit" in result.output
    assert "train" in result.output
    assert "evaluate" in result.output
    assert "publish" in result.output


def test_cli_version_is_available():
    result = CliRunner().invoke(main, ["--version"])

    assert result.exit_code == 0
    assert "cogitron" in result.output


def test_data_audit_writes_json_report(tmp_path, monkeypatch):
    from cogitron.data import audit, ingest

    report = {
        "status": "pass",
        "documents": 3,
        "unique_documents": 3,
        "warnings": [],
    }
    monkeypatch.setattr(ingest, "load_texts_from_source", lambda *args, **kwargs: ["a", "b", "c"])
    monkeypatch.setattr(audit, "audit_texts", lambda *args, **kwargs: report)
    output_path = tmp_path / "reports" / "audit.json"

    result = CliRunner().invoke(
        main,
        ["data-audit", "--source", "toy-corpus", "--json-out", str(output_path)],
    )

    assert result.exit_code == 0, result.output
    assert json.loads(output_path.read_text(encoding="utf-8")) == report
    assert '"status": "pass"' in result.output


def test_data_audit_returns_nonzero_when_quality_gate_fails(monkeypatch):
    from cogitron.data import audit, ingest

    report = {
        "status": "fail",
        "documents": 1,
        "unique_documents": 1,
        "warnings": ["not enough unique documents"],
    }
    monkeypatch.setattr(ingest, "load_texts_from_source", lambda *args, **kwargs: ["one"])
    monkeypatch.setattr(audit, "audit_texts", lambda *args, **kwargs: report)

    result = CliRunner().invoke(main, ["data-audit", "--source", "toy-corpus"])

    assert result.exit_code != 0
    assert "Corpus audit failed" in result.output


def test_generate_rejects_invalid_sampling_options_before_loading_checkpoint():
    result = CliRunner().invoke(
        main,
        [
            "generate",
            "--checkpoint",
            "missing.pt",
            "--prompt",
            "hello",
            "--top-p",
            "0",
        ],
    )

    assert result.exit_code != 0
    assert "Invalid value" in result.output
    assert "top-p" in result.output



def test_publish_rejects_invalid_repo_id_before_contacting_hub(tmp_path, monkeypatch):
    import huggingface_hub

    class UnreachableApi:
        def __init__(self, *args, **kwargs):
            raise AssertionError("invalid repository IDs must be rejected before Hub access")

    monkeypatch.setattr(huggingface_hub, "HfApi", UnreachableApi)
    checkpoint = tmp_path / "latest.pt"
    checkpoint.write_bytes(b"checkpoint")

    result = CliRunner().invoke(
        main,
        [
            "publish",
            "--repo",
            "not-a-valid-repository",
            "--checkpoint",
            str(checkpoint),
        ],
    )

    assert result.exit_code != 0
    assert isinstance(result.exception, ValueError)
    assert "user/Cogitron-LLM" in str(result.exception)
