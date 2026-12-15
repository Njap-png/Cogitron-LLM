from pathlib import Path
import pytest
from cogitron.security import resolve_project_path, validate_ingest_source, validate_public_https_url


def test_resolve_project_path_rejects_parent_traversal(tmp_path):
    with pytest.raises(ValueError, match="inside"):
        resolve_project_path(tmp_path, "../outside.txt")


def test_resolve_project_path_accepts_project_file(tmp_path):
    path = tmp_path / "data.txt"
    path.write_text("data")
    assert resolve_project_path(tmp_path, "data.txt") == path


def test_validate_ingest_source_accepts_huggingface_dataset():
    assert validate_ingest_source("hf://owner/dataset:train", Path(".")) == "hf://owner/dataset:train"


def test_validate_ingest_source_rejects_http_and_local_hosts():
    with pytest.raises(ValueError, match="HTTPS"):
        validate_public_https_url("http://example.com/data.txt")
    with pytest.raises(ValueError, match="Local and internal"):
        validate_public_https_url("https://localhost/data.txt")


def test_validate_ingest_source_rejects_private_ip():
    with pytest.raises(ValueError, match="public IP"):
        validate_public_https_url("https://127.0.0.1/data.txt")
