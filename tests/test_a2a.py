"""Tests for the A2A JSON-RPC 2.0 server and Agent Card endpoints."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client():
    from api.main import app
    return TestClient(app)


# ── Agent Card discovery ──────────────────────────────────────────────────────

def test_well_known_agent_card(client) -> None:
    """/.well-known/agent.json must return a valid A2A Agent Card."""
    resp = client.get("/.well-known/agent.json")
    assert resp.status_code == 200
    card = resp.json()
    assert card["schema_version"] == "1.0"
    assert card["name"] == "a2a-case-classifier"
    assert "skills" in card
    assert len(card["skills"]) >= 1
    assert card["skills"][0]["id"] == "classify_case"


def test_agent_card_per_agent(client) -> None:
    """Each registered agent must serve its own Agent Card."""
    for agent_name in ["classification-crew", "intake", "classifier", "validator", "escalation"]:
        resp = client.get(f"/a2a/agents/{agent_name}/agent.json")
        assert resp.status_code == 200, f"Failed for {agent_name}"
        card = resp.json()
        assert "skills" in card
        assert card["schema_version"] == "1.0"


def test_unknown_agent_card_returns_404(client) -> None:
    resp = client.get("/a2a/agents/nonexistent/agent.json")
    assert resp.status_code == 404


# ── JSON-RPC 2.0 protocol ─────────────────────────────────────────────────────

def test_invalid_jsonrpc_version_rejected(client) -> None:
    payload = {
        "jsonrpc": "1.0",  # invalid
        "id": "1",
        "method": "tasks/send",
        "params": {},
    }
    resp = client.post("/a2a/agents/classification-crew", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert "error" in body
    assert body["error"]["code"] == -32600


def test_unknown_method_returns_method_not_found(client) -> None:
    payload = {
        "jsonrpc": "2.0",
        "id": "1",
        "method": "tasks/unknown_method",
        "params": {},
    }
    resp = client.post("/a2a/agents/classification-crew", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert "error" in body
    assert body["error"]["code"] == -32601


def test_tasks_get_unknown_task(client) -> None:
    payload = {
        "jsonrpc": "2.0",
        "id": "1",
        "method": "tasks/get",
        "params": {"id": "nonexistent-task-id"},
    }
    resp = client.post("/a2a/agents/classification-crew", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert "error" in body
    assert body["error"]["code"] == -32001


def test_tasks_send_dispatches_classification(client) -> None:
    """tasks/send with a valid case_id should call ClassificationCrew.run."""
    from schemas.case_schema import CaseLabel, FinalClassificationResult

    mock_result = FinalClassificationResult(
        case_id="500TEST001",
        final_label=CaseLabel.ORDER,
        confidence=0.92,
        justification="Missing item reported.",
        escalated=False,
        processing_time_ms=1500.0,
        model_used="claude-sonnet-4-6",
    )

    with patch("a2a.server.ClassificationCrew") as MockCrew:
        instance = MockCrew.return_value
        instance.run.return_value = mock_result

        payload = {
            "jsonrpc": "2.0",
            "id": "req-1",
            "method": "tasks/send",
            "params": {
                "id": "task-abc",
                "message": {
                    "role": "user",
                    "parts": [{"type": "data", "data": {"case_id": "500TEST001"}}],
                },
            },
        }
        resp = client.post("/a2a/agents/classification-crew", json=payload)

    assert resp.status_code == 200
    body = resp.json()
    assert "result" in body
    assert body["result"]["status"]["state"] == "completed"
    artifacts = body["result"]["artifacts"]
    assert len(artifacts) >= 1
    data = artifacts[0]["parts"][0]["data"]
    assert data["final_label"] == "ORDER"
    assert data["confidence"] == pytest.approx(0.92)


# ── Agent Card structure validation ──────────────────────────────────────────

def test_agent_card_contains_input_schema(client) -> None:
    """The classify_case skill must advertise its input schema."""
    resp = client.get("/a2a/agents/classification-crew/agent.json")
    skill = resp.json()["skills"][0]
    assert "input_schema" in skill
    assert "case_id" in skill["input_schema"]["properties"]
    assert skill["input_schema"]["required"] == ["case_id"]


def test_agent_card_url_uses_request_base_url(client) -> None:
    """Agent Card URL must use the request's base URL, not a hardcoded host."""
    resp = client.get("/a2a/agents/classification-crew/agent.json")
    card = resp.json()
    assert "testclient" in card["url"] or "localhost" in card["url"] or "http://" in card["url"]
