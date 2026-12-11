from __future__ import annotations

from fastapi.testclient import TestClient

from sigap.api import create_app


def test_healthz(settings):
    client = TestClient(create_app(settings))
    body = client.get("/healthz").json()
    assert body["status"] == "ok"
    assert body["chunks"] >= 5


def test_ask_endpoint(settings):
    client = TestClient(create_app(settings))
    resp = client.post("/ask", json={"text": "Cek stok ayam fillet", "outlet_id": "kemang"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["intent"] == "stock"
    assert "18 kg" in body["answer"]
    assert body["trace_id"].startswith("TRC-")


def test_metrics_and_handoffs_endpoints(settings):
    client = TestClient(create_app(settings))
    client.post("/ask", json={"text": "Hitung PPh 21 karyawan"})
    metrics = client.get("/metrics").json()
    assert metrics["requests"] == 1
    assert client.get("/handoffs").json()["items"]


def test_rejects_too_short_input(settings):
    client = TestClient(create_app(settings))
    assert client.post("/ask", json={"text": "?"}).status_code == 422
