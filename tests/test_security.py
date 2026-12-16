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



def test_validate_public_https_url_rejects_credentials_and_custom_ports():
    with pytest.raises(ValueError, match="credentials and custom ports"):
        validate_public_https_url("https://user:pass@example.com/data.txt")
    with pytest.raises(ValueError, match="credentials and custom ports"):
        validate_public_https_url("https://example.com:8443/data.txt")


def test_validate_public_https_url_rejects_mixed_public_and_private_dns(monkeypatch):
    import socket

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *args, **kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.5", 443)),
        ],
    )
    with pytest.raises(ValueError, match="public IP"):
        validate_public_https_url("https://mixed.example/data.txt")


def test_resolve_project_path_rejects_symlink_escape(tmp_path):
    outside = tmp_path.parent / f"{tmp_path.name}-outside.txt"
    outside.write_text("outside")
    link = tmp_path / "linked.txt"
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation is not available")
    with pytest.raises(ValueError, match="inside"):
        resolve_project_path(tmp_path, "linked.txt")



def test_download_redirect_handler_revalidates_each_redirect():
    from urllib.request import Request

    from cogitron.data.ingest import _SafeRedirectHandler

    handler = _SafeRedirectHandler()
    request = Request("https://example.com/data.txt")
    with pytest.raises(ValueError, match="HTTPS"):
        handler.redirect_request(
            request,
            None,
            302,
            "Found",
            {},
            "http://127.0.0.1/private.txt",
        )
