import asyncio
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import RetryPolicy

import week1_async_agent.agent as agent_module
import week1_async_agent.app as app_module
from week1_async_agent.agent import (
    TransientUpstreamError,
    TriageReport,
    TriageState,
    build_triage_graph,
)


def test_tools_node_retries_transient_error_and_recovers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Flaky TXN-503 tool failing twice must recover on attempt 3 via RetryPolicy."""
    attempts = 0
    investigate_calls = 0

    @tool
    async def flaky_lookup(transaction_id: str) -> str:
        """Simulate a ledger endpoint returning 503 twice before recovering."""
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise TransientUpstreamError(f"Simulated 503 for {transaction_id} (attempt {attempts})")
        return f"SETTLED | {transaction_id} recovered on attempt {attempts}"

    async def fake_investigate(state: TriageState) -> dict[str, Any]:
        nonlocal investigate_calls
        investigate_calls += 1
        if investigate_calls == 1:
            return {
                "messages": [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "flaky_lookup",
                                "args": {"transaction_id": "TXN-503"},
                                "id": "call_503",
                                "type": "tool_call",
                            }
                        ],
                    )
                ]
            }
        return {"messages": [AIMessage(content="TXN-503 confirmed settled after retry.")]}

    async def fake_synthesize(state: TriageState, config: RunnableConfig) -> dict[str, Any]:
        thread_id = str(config.get("configurable", {}).get("thread_id", ""))
        return {
            "structured_response": TriageReport(
                thread_id=thread_id,
                transaction_id="TXN-503",
                severity="LOW",
                root_cause="Transient ledger outage resolved cleanly",
                recommended_action="No manual action required",
                runbook_citations=[],
            )
        }

    monkeypatch.setattr(agent_module, "investigate_node", fake_investigate)
    monkeypatch.setattr(agent_module, "synthesize_node", fake_synthesize)

    fast_policy = RetryPolicy(
        initial_interval=0.01,
        backoff_factor=1.5,
        max_interval=0.05,
        max_attempts=3,
        jitter=False,
        retry_on=(TransientUpstreamError,),
    )
    graph = build_triage_graph(
        checkpointer=MemorySaver(),
        tools=[flaky_lookup],
        tool_retry_policy=fast_policy,
    )

    result = asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage(content="Check TXN-503")]},
            config={"configurable": {"thread_id": "thread-retry-503"}},
        )
    )

    assert attempts == 3
    # investigate only ran twice (before tools + after recovered tools), never re-run per retry
    assert investigate_calls == 2
    tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1
    assert "recovered on attempt 3" in str(tool_msgs[0].content)
    assert result["structured_response"].approval_status == "AUTO_APPROVED"


def test_tools_node_does_not_retry_value_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Deterministic ValueError must convert to a ToolMessage on attempt 1 with zero retries."""
    attempts = 0
    investigate_calls = 0

    @tool
    async def strict_lookup(transaction_id: str) -> str:
        """Reject malformed transaction IDs deterministically."""
        nonlocal attempts
        attempts += 1
        raise ValueError(f"Invalid transaction ID format: {transaction_id}")

    async def fake_investigate(state: TriageState) -> dict[str, Any]:
        nonlocal investigate_calls
        investigate_calls += 1
        if investigate_calls == 1:
            return {
                "messages": [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "strict_lookup",
                                "args": {"transaction_id": "BAD-ID"},
                                "id": "call_bad",
                                "type": "tool_call",
                            }
                        ],
                    )
                ]
            }
        return {"messages": [AIMessage(content="Malformed transaction ID reported.")]}

    async def fake_synthesize(state: TriageState, config: RunnableConfig) -> dict[str, Any]:
        thread_id = str(config.get("configurable", {}).get("thread_id", ""))
        return {
            "structured_response": TriageReport(
                thread_id=thread_id,
                transaction_id="BAD-ID",
                severity="LOW",
                root_cause="Invalid transaction ID provided",
                recommended_action="Verify transaction ID with caller",
                runbook_citations=[],
            )
        }

    monkeypatch.setattr(agent_module, "investigate_node", fake_investigate)
    monkeypatch.setattr(agent_module, "synthesize_node", fake_synthesize)

    fast_policy = RetryPolicy(
        initial_interval=0.01,
        max_attempts=3,
        jitter=False,
        retry_on=(TransientUpstreamError,),
    )
    graph = build_triage_graph(
        checkpointer=MemorySaver(),
        tools=[strict_lookup],
        tool_retry_policy=fast_policy,
    )

    result = asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage(content="Check BAD-ID")]},
            config={"configurable": {"thread_id": "thread-bad-id"}},
        )
    )

    assert attempts == 1
    tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1
    assert "Invalid transaction ID format" in str(tool_msgs[0].content)


def test_history_endpoint_returns_checkpoint_chain_and_404_for_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GET /v1/triage/{thread_id}/history returns newest-first checkpoints and 404 when missing."""

    async def fake_investigate(state: TriageState) -> dict[str, Any]:
        return {
            "messages": [
                ToolMessage(
                    content="FAILED | Error: DUPLICATE_IDEMPOTENCY_KEY on TXN-902",
                    tool_call_id="mock-call-902",
                )
            ]
        }

    async def fake_synthesize(state: TriageState, config: RunnableConfig) -> dict[str, Any]:
        thread_id = str(config.get("configurable", {}).get("thread_id", ""))
        return {
            "structured_response": TriageReport(
                thread_id=thread_id,
                transaction_id="TXN-902",
                severity="LOW",
                root_cause="Duplicate reconciliation webhook",
                recommended_action="Mark duplicate event SKIPPED_DUPLICATE",
                runbook_citations=["reconciliation_runbook.md"],
            )
        }

    async def noop_audit(*args: Any, **kwargs: Any) -> None:
        return None

    monkeypatch.setattr(agent_module, "investigate_node", fake_investigate)
    monkeypatch.setattr(agent_module, "synthesize_node", fake_synthesize)

    shared_graph = build_triage_graph(checkpointer=MemorySaver())
    monkeypatch.setattr(app_module, "get_active_agent", lambda: shared_graph)
    monkeypatch.setattr(app_module, "record_triage_audit", noop_audit)

    client = TestClient(app_module.app)

    # 1. Unknown thread must return 404
    missing_resp = client.get("/v1/triage/unknown-thread/history")
    assert missing_resp.status_code == 404

    # 2. Run high-risk TXN-902 (pauses) and then approve it (completes)
    start_resp = client.post(
        "/v1/triage",
        json={"message": "Transaction TXN-902 failed during reconciliation."},
    )
    assert start_resp.status_code == 202
    thread_id = start_resp.json()["thread_id"]

    approve_resp = client.post(
        f"/v1/triage/{thread_id}/approve",
        json={"approved": True, "reviewer": "vikas-oncall", "notes": "Confirmed SETTLED."},
    )
    assert approve_resp.status_code == 200

    # 3. Full history shows newest-first checkpoints linked by parent_checkpoint_id
    hist_resp = client.get(f"/v1/triage/{thread_id}/history")
    assert hist_resp.status_code == 200
    body = hist_resp.json()
    assert body["thread_id"] == thread_id
    assert body["total_returned"] == len(body["checkpoints"])
    assert body["total_returned"] >= 4

    checkpoints = body["checkpoints"]
    # Newest checkpoint is the completed post-approval state
    assert checkpoints[0]["next_nodes"] == []
    assert checkpoints[0]["approval_status"] == "APPROVED"
    assert checkpoints[0]["parent_checkpoint_id"] == checkpoints[1]["checkpoint_id"]

    # Earlier paused checkpoint must be preserved in history
    assert any(
        cp["has_pending_interrupt"] and cp["next_nodes"] == ["human_approval"] for cp in checkpoints
    )

    # 4. Query parameter limit=2 caps the response cleanly
    limited_resp = client.get(f"/v1/triage/{thread_id}/history?limit=2")
    assert limited_resp.status_code == 200
    assert limited_resp.json()["total_returned"] == 2
