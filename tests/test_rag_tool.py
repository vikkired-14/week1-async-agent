from unittest.mock import AsyncMock

import httpx
import pytest

import week1_async_agent.agent as agent_module
import week1_async_agent.app as app_module


async def test_search_runbooks_formats_xml_chunks(monkeypatch: pytest.MonkeyPatch):
    mock_rows = [
        {
            "doc_id": "reconciliation_runbook.md",
            "section_title": "Duplicate Idempotency Key During Reconciliation",
            "error_codes": ["DUPLICATE_IDEMPOTENCY_KEY"],
            "content": "Mark duplicate event as SKIPPED_DUPLICATE. Never delete original key.",
        }
    ]
    mock_search = AsyncMock(return_value=mock_rows)
    monkeypatch.setattr(agent_module, "hybrid_search_runbooks", mock_search)

    output = await agent_module.search_runbooks.ainvoke({"query": "DUPLICATE_IDEMPOTENCY_KEY"})

    assert 'source="reconciliation_runbook.md"' in output
    assert 'section="Duplicate Idempotency Key During Reconciliation"' in output
    assert "SKIPPED_DUPLICATE" in output
    mock_search.assert_awaited_once()


async def test_search_runbooks_handles_empty_results(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(agent_module, "hybrid_search_runbooks", AsyncMock(return_value=[]))

    output = await agent_module.search_runbooks.ainvoke({"query": "UNKNOWN_ERR"})
    assert output == "No matching operational runbooks found."


async def test_readiness_returns_503_when_db_unavailable(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(app_module, "check_db_ready", AsyncMock(return_value=False))

    transport = httpx.ASGITransport(app=app_module.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/health/ready")

    assert response.status_code == 503
    assert response.json()["database"] == "disconnected"
