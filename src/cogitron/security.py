"""Input and path validation for the local Cogitron dashboard."""
from __future__ import annotations
import ipaddress
import re
import socket
from pathlib import Path
from urllib.parse import urlparse


def resolve_project_path(root: Path, value: str | Path) -> Path:
    path = Path(value)
    resolved = (path if path.is_absolute() else root / path).resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError("Path must stay inside the Cogitron project directory") from exc
    return resolved


def validate_public_https_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        raise ValueError("Dataset URLs must use HTTPS")
    if parsed.username or parsed.password or parsed.port not in (None, 443):
        raise ValueError("Dataset URL credentials and custom ports are not allowed")
    host = parsed.hostname.rstrip(".").lower()
    if host in {"localhost", "localhost.localdomain"} or host.endswith((".localhost", ".local", ".internal")):
        raise ValueError("Local and internal dataset hosts are not allowed")
    try:
        addresses = {ipaddress.ip_address(host)}
    except ValueError:
        try:
            addresses = {ipaddress.ip_address(item[4][0]) for item in
                         socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)}
        except OSError as exc:
            raise ValueError(f"Could not resolve dataset host: {host}") from exc
    if not addresses or any(not address.is_global for address in addresses):
        raise ValueError("Dataset URL must resolve only to public IP addresses")
    return url


def validate_ingest_source(source: str, project_root: Path) -> str:
    value = str(source or "").strip()
    if not value or len(value) > 2048:
        raise ValueError("Dataset source must contain 1–2048 characters")
    if value.startswith("hf://"):
        if not re.fullmatch(r"hf://[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?::[A-Za-z0-9_.-]+)?", value):
            raise ValueError("Hugging Face source must be hf://owner/dataset[:split]")
        return value
    if value.startswith(("https://", "http://")):
        validate_public_https_url(value)
        return value
    path = resolve_project_path(project_root, value)
    if not path.exists():
        raise ValueError("Local dataset path does not exist inside the project directory")
    return str(path)
