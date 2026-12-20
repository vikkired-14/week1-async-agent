import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

import week1_async_agent.app as app_module
from week1_async_agent.agent import TriageReport


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app_module.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


async def test_health_check_exposes_config_without_secrets(client: httpx.AsyncClient):
    response = await client.get("/health")
    assert response.status_code == 200

    body = response.json()
    assert body["status"] == "ok"
    assert "primary_model" in body
    assert "google_api_key" not in body


async def test_triage_happy_path(client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch):
    fake_report = TriageReport(
        transaction_id="TXN-902",
        severity="HIGH",
        root_cause="DUPLICATE_IDEMPOTENCY_KEY during reconciliation",
        recommended_action="Inspect batch replay logs and clear duplicate key.",
    )
    mock_ainvoke = AsyncMock(return_value={"structured_response": fake_report})
    monkeypatch.setattr(app_module.triage_agent, "ainvoke", mock_ainvoke)

    response = await client.post(
        "/v1/triage",
        json={"message": "Transaction TXN-902 failed during reconciliation."},
    )

    assert response.status_code == 200
    assert response.json()["transaction_id"] == "TXN-902"
    assert response.json()["severity"] == "HIGH"
    mock_ainvoke.assert_awaited_once()


async def test_triage_rejects_short_message_with_422(client: httpx.AsyncClient):
    response = await client.post("/v1/triage", json={"message": "hi"})
    assert response.status_code == 422


async def test_triage_returns_504_on_timeout(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
):
    async def slow_ainvoke(*args: Any, **kwargs: Any) -> dict[str, Any]:
        await asyncio.sleep(1.0)
        return {}

    monkeypatch.setattr(app_module.triage_agent, "ainvoke", slow_ainvoke)
    monkeypatch.setattr(app_module.settings, "agent_timeout_seconds", 0.05)

    response = await client.post(
        "/v1/triage",
        json={"message": "Transaction TXN-902 timed out."},
    )

    assert response.status_code == 504
    assert "timed out" in response.json()["detail"].lower()


async def test_triage_returns_502_on_upstream_error(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
):
    mock_ainvoke = AsyncMock(side_effect=RuntimeError("Gemini 500 internal error"))
    monkeypatch.setattr(app_module.triage_agent, "ainvoke", mock_ainvoke)

    response = await client.post(
        "/v1/triage",
        json={"message": "Transaction TXN-902 failed during reconciliation."},
    )

    assert response.status_code == 502


async def test_triage_stream_emits_expected_sse_frames(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
):
    fake_report = TriageReport(
        transaction_id="TXN-902",
        severity="HIGH",
        root_cause="DUPLICATE_IDEMPOTENCY_KEY",
        recommended_action="Deduplicate reconciliation batch.",
    )

    async def fake_astream_events(*args: Any, **kwargs: Any) -> AsyncIterator[dict[str, Any]]:
        yield {
            "event": "on_tool_start",
            "name": "lookup_transaction",
            "data": {"input": {"transaction_id": "TXN-902"}},
        }
        yield {
            "event": "on_tool_end",
            "name": "lookup_transaction",
            "data": {"output": "FAILED | Error: DUPLICATE_IDEMPOTENCY_KEY"},
        }
        yield {
            "event": "on_chain_end",
            "name": "LangGraph",
            "data": {"output": {"structured_response": fake_report}},
        }

    monkeypatch.setattr(app_module.triage_agent, "astream_events", fake_astream_events)

    response = await client.post(
        "/v1/triage/stream/legacy",
        json={"message": "Transaction TXN-902 failed during reconciliation."},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")

    frames = [block for block in response.text.strip().split("\n\n") if block]
    parsed = []
    for frame in frames:
        lines = frame.splitlines()
        event_name = lines[0].removeprefix("event: ")
        payload = json.loads(lines[1].removeprefix("data: "))
        parsed.append((event_name, payload))

    assert [name for name, _ in parsed] == [
        "tool_start",
        "tool_end",
        "final_report",
        "done",
    ]
    assert parsed[2][1]["transaction_id"] == "TXN-902"
    assert isinstance(parsed[3][1]["latency_ms"], int)
