from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from week1_async_agent.agent import TriageReport, TriageState
from week1_async_agent.subgraphs import (
    build_composed_triage_graph,
    build_investigation_subgraph,
    build_remediation_subgraph,
)


def _sample_report(severity: str = "LOW", txn_id: str = "TXN-901") -> TriageReport:
    return TriageReport(
        transaction_id=txn_id,
        severity=severity,  # type: ignore[arg-type]
        root_cause="Synthetic test root cause",
        recommended_action="Synthetic test action",
        approval_status="AUTO_APPROVED",
    )


@pytest.mark.asyncio
async def test_remediation_subgraph_standalone_auto_approves_low_risk() -> None:
    remediation = build_remediation_subgraph()
    result = await remediation.ainvoke(
        {
            "messages": [
                HumanMessage(content="Check TXN-901"),
                ToolMessage(
                    content="SETTLED | No errors", name="lookup_transaction", tool_call_id="t1"
                ),
            ],
            "structured_response": _sample_report(severity="LOW", txn_id="TXN-901"),
        }
    )
    report: TriageReport = result["structured_response"]
    assert result["requires_approval"] is False
    assert report.severity == "LOW"
    assert report.approval_status == "AUTO_APPROVED"


@pytest.mark.asyncio
async def test_investigation_subgraph_runs_without_remediation_side_effects() -> None:
    async def fake_investigate(state: TriageState) -> dict[str, Any]:
        return {
            "messages": [
                ToolMessage(
                    content="FAILED | DUPLICATE_IDEMPOTENCY_KEY",
                    name="lookup_transaction",
                    tool_call_id="t2",
                ),
                AIMessage(content="Found duplicate idempotency key on TXN-902."),
            ]
        }

    async def fake_synthesize(state: TriageState) -> dict[str, Any]:
        return {"structured_response": _sample_report(severity="LOW", txn_id="TXN-902")}

    investigation = build_investigation_subgraph(
        investigate_fn=fake_investigate,
        synthesize_fn=fake_synthesize,
        tools=[],
    )
    result = await investigation.ainvoke(
        {"messages": [HumanMessage(content="Investigate TXN-902")]}
    )

    # Investigation alone does NOT mutate policy flags or pause for HITL
    assert "__interrupt__" not in result
    assert result["structured_response"].severity == "LOW"
    assert result.get("requires_approval") is None


@pytest.mark.asyncio
async def test_composed_graph_propagates_interrupt_and_resumes_across_subgraphs() -> None:
    async def fake_investigate(state: TriageState) -> dict[str, Any]:
        return {
            "messages": [
                ToolMessage(
                    content="FAILED | Error: DUPLICATE_IDEMPOTENCY_KEY",
                    name="lookup_transaction",
                    tool_call_id="t3",
                ),
                AIMessage(content="Investigation complete."),
            ]
        }

    async def fake_synthesize(state: TriageState) -> dict[str, Any]:
        # Simulate LLM wrongly trying to downgrade a high-risk error to LOW
        return {"structured_response": _sample_report(severity="LOW", txn_id="TXN-902")}

    investigation = build_investigation_subgraph(
        investigate_fn=fake_investigate,
        synthesize_fn=fake_synthesize,
        tools=[],
    )
    remediation = build_remediation_subgraph()
    composed = build_composed_triage_graph(
        investigation_subgraph=investigation,
        remediation_subgraph=remediation,
        checkpointer=MemorySaver(),
    )

    config: RunnableConfig = {"configurable": {"thread_id": "subgraph-hitl-1"}}

    # Step 1: Parent runs investigation -> enters remediation -> pauses on interrupt()
    paused = await composed.ainvoke(
        {"messages": [HumanMessage(content="Investigate TXN-902")]},
        config=config,
    )
    assert "__interrupt__" in paused
    assert paused["__interrupt__"][0].value["severity"] == "HIGH"
    # While paused inside a child subgraph, the parent graph hasn't received the child's
    # final output yet; inspect the child subgraph snapshot via subgraphs=True.
    parent_snapshot = await composed.aget_state(config, subgraphs=True)
    child_state = parent_snapshot.tasks[0].state
    assert child_state is not None
    child_values = child_state.values
    assert isinstance(child_values, dict)
    child_report: TriageReport = child_values["structured_response"]
    assert child_report.severity == "HIGH"
    assert child_report.approval_status == "PENDING_APPROVAL"

    # Step 2: Resuming the PARENT graph continues inside the child remediation subgraph
    resumed = await composed.ainvoke(
        Command(resume={"approved": True, "reviewer": "oncall-lead", "notes": "Verified ledger"}),
        config=config,
    )
    assert "__interrupt__" not in resumed
    final_report: TriageReport = resumed["structured_response"]
    assert final_report.severity == "HIGH"
    assert final_report.approval_status == "APPROVED"
    assert final_report.reviewer_notes is not None
    assert "oncall-lead" in final_report.reviewer_notes
