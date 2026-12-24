import json
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver

import week1_async_agent.agent as agent_module
import week1_async_agent.app as app_module
from week1_async_agent.agent import TriageReport, TriageState, build_triage_graph


def parse_sse_events(raw_body: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse raw text/event-stream body into a list of (event_name, json_data) tuples."""
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_body.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.removeprefix("event:").strip()
            elif line.startswith("data:"):
                data_lines.append(line.removeprefix("data:").strip())
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


@pytest.fixture
def streaming_client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Offline FastAPI TestClient wired to a shared MemorySaver graph."""

    async def fake_investigate(state: TriageState) -> dict[str, Any]:
        latest = str(state["messages"][-1].content)
        if "TXN-902" in latest:
            return {
                "messages": [
                    ToolMessage(
                        content="FAILED | Error: DUPLICATE_IDEMPOTENCY_KEY on TXN-902",
                        tool_call_id="mock-call-902",
                    )
                ]
            }
        return {"messages": [AIMessage(content="SETTLED | Amount: 4500.00 | No errors on TXN-901")]}

    async def fake_synthesize(state: TriageState, config: RunnableConfig) -> dict[str, Any]:
        thread_id = str(config.get("configurable", {}).get("thread_id", ""))
        initial = str(state["messages"][0].content)
        txn_id = "TXN-902" if "TXN-902" in initial else "TXN-901"
        return {
            "structured_response": TriageReport(
                thread_id=thread_id,
                transaction_id=txn_id,
                severity="LOW",
                root_cause=f"Simulated root cause for {txn_id}",
                recommended_action=f"Simulated remediation for {txn_id}",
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

    return TestClient(app_module.app)


def test_stream_low_risk_emits_node_updates_and_completed(streaming_client: TestClient) -> None:
    response = streaming_client.post(
        "/v1/triage/stream",
        json={"message": "Check settled transaction TXN-901."},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")

    events = parse_sse_events(response.text)
    names = [name for name, _ in events]

    assert names[0] == "thread_started"
    assert "node_update" in names
    assert names[-1] == "completed"
    assert "approval_required" not in names

    completed_payload = events[-1][1]
    assert completed_payload["thread_id"] == response.headers["X-Thread-ID"]
    assert completed_payload["report"]["approval_status"] == "AUTO_APPROVED"


def test_stream_high_risk_emits_approval_required_and_resumes(
    streaming_client: TestClient,
) -> None:
    response = streaming_client.post(
        "/v1/triage/stream",
        json={"message": "Transaction TXN-902 failed during reconciliation."},
    )
    assert response.status_code == 200

    events = parse_sse_events(response.text)
    names = [name for name, _ in events]

    assert names[0] == "thread_started"
    assert names[-1] == "approval_required"
    assert "completed" not in names

    thread_id = events[0][1]["thread_id"]
    approval_payload = events[-1][1]
    assert approval_payload["interrupt"]["transaction_id"] == "TXN-902"
    assert approval_payload["report"]["severity"] == "HIGH"
    assert approval_payload["report"]["approval_status"] == "PENDING_APPROVAL"

    # Resuming the thread started via /stream must work seamlessly on /approve
    approve_resp = streaming_client.post(
        f"/v1/triage/{thread_id}/approve",
        json={
            "approved": True,
            "reviewer": "vikas-oncall",
            "notes": "Verified original ledger entry is SETTLED.",
        },
    )
    assert approve_resp.status_code == 200
    assert approve_resp.json()["approval_status"] == "APPROVED"


def test_stream_mid_flight_exception_emits_in_band_error_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def crashing_investigate(state: TriageState) -> dict[str, Any]:
        raise RuntimeError("Simulated upstream LLM outage")

    async def noop_audit(*args: Any, **kwargs: Any) -> None:
        return None

    monkeypatch.setattr(agent_module, "investigate_node", crashing_investigate)
    shared_graph = build_triage_graph(checkpointer=MemorySaver())
    monkeypatch.setattr(app_module, "get_active_agent", lambda: shared_graph)
    monkeypatch.setattr(app_module, "record_triage_audit", noop_audit)

    client = TestClient(app_module.app)
    response = client.post(
        "/v1/triage/stream",
        json={"message": "Triage TXN-902"},
    )
    assert response.status_code == 200

    events = parse_sse_events(response.text)
    names = [name for name, _ in events]
    assert names == ["thread_started", "error"]
    assert "detail" in events[-1][1]
