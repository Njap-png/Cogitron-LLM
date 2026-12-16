from __future__ import annotations

from fastapi.testclient import TestClient

from cogitron.dashboard.app import create_app


def test_dashboard_serves_single_page_and_presets(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        page = client.get("/")
        presets = client.get("/api/presets")

    assert page.status_code == 200
    assert "Cogitron" in page.text
    assert presets.status_code == 200
    ids = {item["id"] for item in presets.json()["presets"]}
    assert {"wikitext", "tinystories", "shakespeare"} <= ids


def test_dashboard_rejects_config_path_outside_project(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        response = client.get("/api/config", params={"path": "../outside.yaml"})

    assert response.status_code == 400
    assert "inside" in response.json()["detail"]


def test_dashboard_validates_ingest_request_before_queueing(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        response = client.post("/api/ingest", json={"source": ""})

    assert response.status_code == 422
    assert client.get("/api/jobs").json()["jobs"] == []
