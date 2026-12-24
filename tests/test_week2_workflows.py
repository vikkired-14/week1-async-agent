import asyncio
from typing import Any

import pytest
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

import week1_async_agent.agent as agent_module
from week1_async_agent.agent import (
    TriageReport,
    TriageState,
    build_triage_graph,
    policy_check_node,
    route_by_risk,
)


def test_policy_check_overrides_llm_low_severity_for_high_risk_code() -> None:
    """Deterministic policy must override Gemini even if Gemini guesses LOW severity."""
    state: TriageState = {
        "messages": [
            HumanMessage(content="Triage TXN-902"),
            ToolMessage(
                content="FAILED | Error: DUPLICATE_IDEMPOTENCY_KEY during reconciliation",
                tool_call_id="call_1",
            ),
        ],
        "structured_response": TriageReport(
            transaction_id="TXN-902",
            severity="LOW",
            root_cause="Duplicate webhook replay",
            recommended_action="Mark SKIPPED_DUPLICATE after verifying SETTLED status",
        ),
        "requires_approval": False,
    }

    result = asyncio.run(policy_check_node(state))

    assert result["requires_approval"] is True
    assert result["structured_response"].severity == "HIGH"
    assert result["structured_response"].approval_status == "PENDING_APPROVAL"


def test_policy_check_auto_approves_low_risk_settled_transaction() -> None:
    """Routine settled transactions should auto-approve without human intervention."""
    state: TriageState = {
        "messages": [
            HumanMessage(content="Check TXN-901"),
            ToolMessage(content="SETTLED | Amount: 4500.00 | No errors", tool_call_id="call_2"),
        ],
        "structured_response": TriageReport(
            transaction_id="TXN-901",
            severity="LOW",
            root_cause="Transaction settled normally",
            recommended_action="No action required",
        ),
        "requires_approval": False,
    }

    result = asyncio.run(policy_check_node(state))

    assert result["requires_approval"] is False
    assert result["structured_response"].severity == "LOW"
    assert result["structured_response"].approval_status == "AUTO_APPROVED"


def test_route_by_risk_branches_deterministically() -> None:
    base_state: TriageState = {
        "messages": [],
        "structured_response": None,
        "requires_approval": True,
    }
    assert route_by_risk(base_state) == "human_approval"

    base_state["requires_approval"] = False
    assert route_by_risk(base_state) == "end"


def test_interrupt_pause_and_resume_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify full pause -> aget_state inspection -> Command(resume=...) offline via MemorySaver."""

    async def fake_investigate(state: TriageState) -> dict[str, Any]:
        return {
            "messages": [
                ToolMessage(
                    content="Observed DUPLICATE_IDEMPOTENCY_KEY on TXN-902.",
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
                severity="LOW",  # Deliberately wrong to prove policy_check overrides it
                root_cause="Duplicate reconciliation webhook",
                recommended_action="Mark duplicate event as SKIPPED_DUPLICATE",
                runbook_citations=["reconciliation_runbook.md"],
            )
        }

    monkeypatch.setattr(agent_module, "investigate_node", fake_investigate)
    monkeypatch.setattr(agent_module, "synthesize_node", fake_synthesize)

    graph = build_triage_graph(checkpointer=MemorySaver())
    cfg: RunnableConfig = {"configurable": {"thread_id": "unit-test-thread-902"}}

    async def run_lifecycle() -> None:
        # 1. Initial run must pause at human_approval_node
        paused = await graph.ainvoke(
            {"messages": [HumanMessage(content="Please triage TXN-902")]},
            config=cfg,
        )
        assert "__interrupt__" in paused
        assert paused["structured_response"].severity == "HIGH"
        assert paused["structured_response"].approval_status == "PENDING_APPROVAL"

        # 2. aget_state() must reflect paused state awaiting human_approval
        snapshot = await graph.aget_state(cfg)
        assert snapshot.next == ("human_approval",)
        assert snapshot.tasks and snapshot.tasks[0].interrupts

        # 3. Command(resume=...) must finish the graph cleanly
        resumed = await graph.ainvoke(
            Command(
                resume={
                    "approved": True,
                    "reviewer": "vikas-oncall",
                    "notes": "Verified original ledger posting is SETTLED.",
                }
            ),
            config=cfg,
        )
        assert "__interrupt__" not in resumed
        assert resumed["structured_response"].approval_status == "APPROVED"
        assert (
            resumed["structured_response"].reviewer_notes
            == "vikas-oncall: Verified original ledger posting is SETTLED."
        )

        # 4. Final snapshot should have no pending next nodes
        done_snapshot = await graph.aget_state(cfg)
        assert done_snapshot.next == ()

    asyncio.run(run_lifecycle())
