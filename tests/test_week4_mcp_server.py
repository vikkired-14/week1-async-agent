from typing import Any

import pytest
from mcp import Client

from week1_async_agent.mcp_server import mcp


@pytest.mark.asyncio
async def test_mcp_lists_expected_tools_and_schemas() -> None:
    async with Client(mcp, raise_exceptions=True) as client:
        tools_result = await client.list_tools()
        tool_names = {tool.name for tool in tools_result.tools}
        assert {"lookup_transaction", "search_runbooks"} <= tool_names


@pytest.mark.asyncio
async def test_mcp_lookup_transaction_tool_returns_ledger_result() -> None:
    async with Client(mcp, raise_exceptions=True) as client:
        result = await client.call_tool("lookup_transaction", {"transaction_id": "TXN-902"})
        assert result.is_error is False
        text = " ".join(getattr(block, "text", "") for block in result.content)
        assert "DUPLICATE_IDEMPOTENCY_KEY" in text


@pytest.mark.asyncio
async def test_mcp_search_runbooks_validates_bounds_and_returns_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_hybrid_search(
        query: str, *, top_k: int = 3, pool: Any = None
    ) -> list[dict[str, Any]]:
        return [
            {
                "doc_id": "reconciliation_runbook.md",
                "title": "Reconciliation Runbook",
                "content": "Handle DUPLICATE_IDEMPOTENCY_KEY by halting retries.",
                "rrf_score": 0.0321,
            }
        ][:top_k]

    monkeypatch.setattr(
        "week1_async_agent.mcp_server.hybrid_search_runbooks",
        fake_hybrid_search,
    )

    async with Client(mcp, raise_exceptions=True) as client:
        bad = await client.call_tool("search_runbooks", {"query": "duplicate", "top_k": 50})
        assert bad.is_error is True

        ok = await client.call_tool("search_runbooks", {"query": "duplicate", "top_k": 1})
        assert ok.is_error is False
        text = " ".join(getattr(block, "text", "") for block in ok.content)
        assert "reconciliation_runbook.md" in text


@pytest.mark.asyncio
async def test_mcp_high_risk_policy_resource() -> None:
    async with Client(mcp, raise_exceptions=True) as client:
        resource = await client.read_resource("triage://policy/high-risk-codes")
        text = " ".join(getattr(item, "text", "") for item in resource.contents)
        assert "DUPLICATE_IDEMPOTENCY_KEY" in text
