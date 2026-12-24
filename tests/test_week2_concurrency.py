import asyncio
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

import week1_async_agent.agent as agent_module
import week1_async_agent.app as app_module
from week1_async_agent.agent import TriageReport, TriageState, build_triage_graph


def test_notify_oncall_fires_once_across_interrupt_and_resume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Alerting in its own node before human_approval must NOT replay on Command(resume=...)."""
    sent_alerts: list[tuple[str, str, str]] = []

    async def spy_send_alert(thread_id: str, report: TriageReport, idempotency_key: str) -> None:
        sent_alerts.append((thread_id, report.transaction_id, idempotency_key))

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

    monkeypatch.setattr(agent_module, "send_oncall_alert", spy_send_alert)
    monkeypatch.setattr(agent_module, "investigate_node", fake_investigate)
    monkeypatch.setattr(agent_module, "synthesize_node", fake_synthesize)

    graph = build_triage_graph(checkpointer=MemorySaver())
    cfg: RunnableConfig = {"configurable": {"thread_id": "thread-alert-once"}}

    async def run_lifecycle() -> None:
        paused = await graph.ainvoke(
            {"messages": [HumanMessage(content="Please triage TXN-902")]},
            config=cfg,
        )
        assert "__interrupt__" in paused
        assert len(sent_alerts) == 1
        assert sent_alerts[0] == ("thread-alert-once", "TXN-902", "alert-thread-alert-once")

        resumed = await graph.ainvoke(
            Command(
                resume={
                    "approved": True,
                    "reviewer": "vikas-oncall",
                    "notes": "Verified SETTLED",
                }
            ),
            config=cfg,
        )
        assert resumed["structured_response"].approval_status == "APPROVED"
        # Critical invariant: resuming human_approval MUST NOT replay notify_oncall
        assert len(sent_alerts) == 1

    asyncio.run(run_lifecycle())


def test_concurrent_same_thread_returns_409_while_different_thread_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two overlapping requests on the same thread_id must return 409; other threads proceed."""
    req1_entered = asyncio.Event()
    release_req1 = asyncio.Event()

    async def slow_investigate(state: TriageState) -> dict[str, Any]:
        latest = str(state["messages"][-1].content)
        if "HOLD_LOCK" in latest:
            req1_entered.set()
            await release_req1.wait()
        return {"messages": [AIMessage(content="SETTLED | Amount: 4500.00 | No errors on TXN-901")]}

    async def fake_synthesize(state: TriageState, config: RunnableConfig) -> dict[str, Any]:
        thread_id = str(config.get("configurable", {}).get("thread_id", ""))
        return {
            "structured_response": TriageReport(
                thread_id=thread_id,
                transaction_id="TXN-901",
                severity="LOW",
                root_cause="Settled cleanly",
                recommended_action="No action needed",
                runbook_citations=[],
            )
        }

    async def noop_audit(*args: Any, **kwargs: Any) -> None:
        return None

    monkeypatch.setattr(agent_module, "investigate_node", slow_investigate)
    monkeypatch.setattr(agent_module, "synthesize_node", fake_synthesize)

    shared_graph = build_triage_graph(checkpointer=MemorySaver())
    monkeypatch.setattr(app_module, "get_active_agent", lambda: shared_graph)
    monkeypatch.setattr(app_module, "record_triage_audit", noop_audit)

    async def run_race() -> None:
        transport = httpx.ASGITransport(app=app_module.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Start Request 1 on thread-race-1 and wait until it holds the lock
            req1_task = asyncio.create_task(
                client.post(
                    "/v1/triage",
                    json={"thread_id": "thread-race-1", "message": "HOLD_LOCK check TXN-901"},
                )
            )
            await req1_entered.wait()

            # 2. Overlapping Request 2 on the SAME thread_id must fail fast with 409 Conflict
            req2_resp = await client.post(
                "/v1/triage",
                json={"thread_id": "thread-race-1", "message": "Follow-up while locked"},
            )
            assert req2_resp.status_code == 409

            # 3. Overlapping Request 3 on a DIFFERENT thread_id must succeed without blocking
            req3_resp = await client.post(
                "/v1/triage",
                json={"thread_id": "thread-other-2", "message": "Independent check TXN-901"},
            )
            assert req3_resp.status_code == 200

            # 4. Release Request 1 and verify it completes cleanly and releases the lock
            release_req1.set()
            req1_resp = await req1_task
            assert req1_resp.status_code == 200

            # 5. Once unlocked, a follow-up on thread-race-1 succeeds normally
            req4_resp = await client.post(
                "/v1/triage",
                json={"thread_id": "thread-race-1", "message": "Follow-up after release"},
            )
            assert req4_resp.status_code == 200

    asyncio.run(run_race())
