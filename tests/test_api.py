from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from aidp.api import create_app


@pytest.fixture(scope="module")
def client(run_result, cfg) -> TestClient:  # type: ignore[no-untyped-def]
    return TestClient(create_app(cfg))


def test_health(client: TestClient, run_result) -> None:  # type: ignore[no-untyped-def]
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["vector_count"] == run_result.chunks_indexed
    assert body["last_run"]["run_id"] == run_result.run_id


def test_search_with_filters(client: TestClient) -> None:
    resp = client.post(
        "/search", json={"query": "offshore wind", "k": 3, "filters": {"doc_type": "earnings_call"}}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["embedding_model"] == "hashing-v1"
    assert body["results"][0]["metadata"]["ticker"] == "BPEN"
    assert all(r["metadata"]["doc_type"] == "earnings_call" for r in body["results"])


def test_search_validation_error(client: TestClient) -> None:
    assert client.post("/search", json={"query": "", "k": 3}).status_code == 422
    assert client.post("/search", json={"query": "x", "k": 500}).status_code == 422


def test_ask(client: TestClient) -> None:
    body = client.post("/ask", json={"question": "What is Ostrander's combined ratio?"}).json()
    assert "92.5%" in body["answer"]
    assert body["answerer"] == "extractive-v1"
    assert body["citations"][0]["ticker"] == "OSTI"


def test_runs_and_quality(client: TestClient, run_result) -> None:  # type: ignore[no-untyped-def]
    runs = client.get("/runs").json()
    assert run_result.run_id in {r["run_id"] for r in runs}
    run = client.get(f"/runs/{run_result.run_id}").json()
    assert {s["dataset"] for s in run["sources"]} == {
        "companies",
        "prices",
        "fundamentals",
        "documents",
    }
    assert run["embedding_version"] == "hashing-v1"
    quality = client.get(f"/quality/{run_result.run_id}").json()
    assert quality["rules_evaluated"] == 25
    assert any(r["rule"] == "lei_format" and not r["passed"] for r in quality["rules"])


def test_unknown_run_404(client: TestClient) -> None:
    assert client.get("/runs/nope").status_code == 404
    assert client.get("/quality/nope").status_code == 404


def test_metrics(client: TestClient) -> None:
    client.get("/health")
    text = client.get("/metrics").text
    assert 'aidp_http_requests_total{method="GET",path="/health",status="200"}' in text
    assert "aidp_vector_count" in text and "aidp_last_run_success 1.0" in text
