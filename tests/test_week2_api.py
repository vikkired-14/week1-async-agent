from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver

import week1_async_agent.agent as agent_module
import week1_async_agent.app as app_module
from week1_async_agent.agent import TriageReport, TriageState, build_triage_graph


@pytest.fixture
def offline_client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """FastAPI TestClient backed by an in-memory MemorySaver graph (no DB or LLM calls)."""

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
                severity="LOW",  # Policy gate must escalate TXN-902 to HIGH, keep TXN-901 LOW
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


def test_get_unknown_thread_returns_404(offline_client: TestClient) -> None:
    response = offline_client.get("/v1/triage/does-not-exist")
    assert response.status_code == 404


def test_approve_unknown_thread_returns_404(offline_client: TestClient) -> None:
    response = offline_client.post(
        "/v1/triage/does-not-exist/approve",
        json={"approved": True, "reviewer": "vikas-oncall", "notes": "Test"},
    )
    assert response.status_code == 404


def test_approve_auto_approved_thread_returns_409(offline_client: TestClient) -> None:
    # 1. Low-risk TXN-901 finishes immediately with 200 AUTO_APPROVED
    start_resp = offline_client.post(
        "/v1/triage",
        json={"message": "Please check settled transaction TXN-901."},
    )
    assert start_resp.status_code == 200
    body = start_resp.json()
    assert body["approval_status"] == "AUTO_APPROVED"
    thread_id = body["thread_id"]

    # 2. Attempting to approve a thread that never paused must return 409 Conflict
    approve_resp = offline_client.post(
        f"/v1/triage/{thread_id}/approve",
        json={"approved": True, "reviewer": "vikas-oncall", "notes": "Not needed"},
    )
    assert approve_resp.status_code == 409


def test_full_hitl_api_lifecycle_and_double_approve_409(offline_client: TestClient) -> None:
    # 1. High-risk TXN-902 pauses at human_approval -> 202 Accepted
    start_resp = offline_client.post(
        "/v1/triage",
        json={"message": "Transaction TXN-902 failed during reconciliation."},
    )
    assert start_resp.status_code == 202
    start_body = start_resp.json()
    thread_id = start_body["thread_id"]
    assert start_resp.headers["X-Thread-ID"] == thread_id
    assert start_body["severity"] == "HIGH"
    assert start_body["approval_status"] == "PENDING_APPROVAL"

    # 2. GET inspection shows PENDING_APPROVAL and exposes the interrupt payload
    inspect_resp = offline_client.get(f"/v1/triage/{thread_id}")
    assert inspect_resp.status_code == 200
    inspect_body = inspect_resp.json()
    assert inspect_body["status"] == "PENDING_APPROVAL"
    assert inspect_body["next_nodes"] == ["human_approval"]
    assert inspect_body["checkpoint_id"] is not None
    assert inspect_body["pending_interrupt"]["transaction_id"] == "TXN-902"

    # 3. Approve resumes the thread -> 200 OK
    approve_resp = offline_client.post(
        f"/v1/triage/{thread_id}/approve",
        json={
            "approved": True,
            "reviewer": "vikas-oncall",
            "notes": "Confirmed original ledger posting is SETTLED.",
        },
    )
    assert approve_resp.status_code == 200
    approve_body = approve_resp.json()
    assert approve_body["approval_status"] == "APPROVED"
    assert (
        approve_body["reviewer_notes"]
        == "vikas-oncall: Confirmed original ledger posting is SETTLED."
    )

    # 4. GET inspection now shows COMPLETED with no pending interrupts
    done_resp = offline_client.get(f"/v1/triage/{thread_id}")
    assert done_resp.status_code == 200
    done_body = done_resp.json()
    assert done_body["status"] == "COMPLETED"
    assert done_body["next_nodes"] == []
    assert done_body["pending_interrupt"] is None
    assert done_body["report"]["approval_status"] == "APPROVED"

    # 5. Accidental second approval on the same thread -> 409 Conflict
    second_approve_resp = offline_client.post(
        f"/v1/triage/{thread_id}/approve",
        json={"approved": True, "reviewer": "vikas-oncall", "notes": "Duplicate click"},
    )
    assert second_approve_resp.status_code == 409
