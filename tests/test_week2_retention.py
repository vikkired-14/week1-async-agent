import asyncio
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver

import week1_async_agent.agent as agent_module
import week1_async_agent.db as db_module
from week1_async_agent.agent import TriageReport, TriageState, build_triage_graph


def test_prune_protects_pending_and_locked_threads_and_supports_dry_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pruning must delete completed threads while protecting PENDING_APPROVAL and locked ones."""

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
        txn_id = "TXN-902" if "TXN-902" in str(state["messages"][0].content) else "TXN-901"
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

    monkeypatch.setattr(agent_module, "investigate_node", fake_investigate)
    monkeypatch.setattr(agent_module, "synthesize_node", fake_synthesize)
    monkeypatch.setattr(db_module, "_pool", None)

    checkpointer = MemorySaver()
    graph = build_triage_graph(checkpointer=checkpointer)

    async def run_scenario() -> None:
        # 1. Completed thread (TXN-901) -> eligible for pruning
        await graph.ainvoke(
            {"messages": [HumanMessage(content="Check settled TXN-901")]},
            config={"configurable": {"thread_id": "t-done"}},
        )
        # 2. Paused HITL thread (TXN-902) -> MUST be protected
        paused = await graph.ainvoke(
            {"messages": [HumanMessage(content="Triage failed TXN-902")]},
            config={"configurable": {"thread_id": "t-pending"}},
        )
        assert "__interrupt__" in paused

        # 3. Completed thread currently locked by another request -> MUST be skipped
        await graph.ainvoke(
            {"messages": [HumanMessage(content="Check settled TXN-901")]},
            config={"configurable": {"thread_id": "t-locked"}},
        )

        candidates = ["t-done", "t-pending", "t-locked"]

        async with db_module.acquire_thread_lock("t-locked"):
            # Dry run reports eligible threads without deleting anything
            dry_res = await db_module.prune_expired_threads(
                graph,
                checkpointer,
                dry_run=True,
                candidate_thread_ids=candidates,
            )
            assert dry_res.scanned == 3
            assert dry_res.dry_run_thread_ids == ["t-done"]
            assert dry_res.pruned_thread_ids == []
            assert dry_res.skipped_pending == 1
            assert dry_res.skipped_locked == 1

            # Confirm t-done still exists after dry_run
            still_there = await graph.aget_state({"configurable": {"thread_id": "t-done"}})
            assert still_there.values

            # Real prune deletes ONLY t-done
            live_res = await db_module.prune_expired_threads(
                graph,
                checkpointer,
                dry_run=False,
                candidate_thread_ids=candidates,
            )
            assert live_res.pruned_thread_ids == ["t-done"]
            assert live_res.skipped_pending == 1
            assert live_res.skipped_locked == 1

        # Verify t-done was deleted while t-pending and t-locked remain intact
        done_snap = await graph.aget_state({"configurable": {"thread_id": "t-done"}})
        pending_snap = await graph.aget_state({"configurable": {"thread_id": "t-pending"}})
        locked_snap = await graph.aget_state({"configurable": {"thread_id": "t-locked"}})
        assert not done_snap.values
        assert pending_snap.next == ("human_approval",)
        assert locked_snap.values

    asyncio.run(run_scenario())
