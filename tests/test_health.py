from fastapi.testclient import TestClient

import main
from tests.conftest import register_and_login


def test_health_always_ok():
    client = TestClient(main.app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_ready_when_graph_initialized():
    client = TestClient(main.app)
    resp = client.get("/ready")
    # With valid fake keys (see conftest.py) the graph should build fine.
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ready"
    assert "llm_provider" in body


def test_ready_reports_503_when_graph_not_initialized(monkeypatch):
    monkeypatch.setattr(main, "react_app", None)
    client = TestClient(main.app)
    resp = client.get("/ready")
    assert resp.status_code == 503
    assert resp.json()["status"] == "not_ready"


def test_query_requires_authentication():
    # AUTHENTICATION, USER OWNERSHIP & SECURE TRIP ACCESS milestone: /query
    # now requires a valid auth cookie - an unauthenticated caller gets 401,
    # not a 422/200. This is the FastAPI dependency (get_current_user)
    # rejecting the request before the route body (and therefore even body
    # validation) ever runs.
    client = TestClient(main.app)
    resp = client.post("/query", json={"question": "hii"})
    assert resp.status_code == 401


def test_query_rejects_empty_question():
    client, _ = register_and_login(main.app)
    resp = client.post("/query", json={"question": ""})
    assert resp.status_code == 422  # Pydantic validation error, min_length=1


def test_query_rejects_overlong_question():
    client, _ = register_and_login(main.app)
    resp = client.post("/query", json={"question": "x" * 3000})
    assert resp.status_code == 422  # max_length=2000


def test_query_fast_path_returns_answer_without_llm_call(monkeypatch):
    client, _ = register_and_login(main.app)
    resp = client.post("/query", json={"question": "hii"})
    assert resp.status_code == 200
    body = resp.json()
    assert "answer" in body
    assert "session_id" in body


def test_rate_limit_returns_429_after_threshold(monkeypatch):
    monkeypatch.setattr(main, "RATE_LIMIT_PER_MINUTE", 3)
    monkeypatch.setattr(main, "_rate_limit_hits", {})
    client, _ = register_and_login(main.app)
    for _ in range(3):
        resp = client.post("/query", json={"question": "hii"})
        assert resp.status_code == 200
    resp = client.post("/query", json={"question": "hii"})
    assert resp.status_code == 429
    assert "Retry-After" in resp.headers
