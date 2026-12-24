import asyncio
import os
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import psycopg
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.types import Command
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

import week1_async_agent.agent as agent_module
import week1_async_agent.db as db_module
from week1_async_agent.agent import TriageReport, TriageState, build_triage_graph
from week1_async_agent.config import get_settings


def _get_live_db_url_or_skip() -> str:
    """Return configured Postgres URL if reachable within 2s, otherwise skip cleanly."""
    db_url = getattr(get_settings(), "database_url", None) or os.getenv("DATABASE_URL")
    if not db_url:
        pytest.skip("DATABASE_URL not configured — skipping live Postgres integration test")

    async def probe() -> None:
        conn = await psycopg.AsyncConnection.connect(db_url, connect_timeout=2)
        await conn.close()

    try:
        asyncio.run(probe())
    except Exception as exc:
        pytest.skip(f"PostgreSQL unreachable ({exc}) — skipping live integration test")

    return str(db_url)


def test_week2_live_postgres_durability_locking_and_safe_pruning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end live Postgres check: restart durability, advisory locks, and safe pruning."""
    db_url = _get_live_db_url_or_skip()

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
                root_cause=f"Live PG test root cause for {txn_id}",
                recommended_action=f"Live PG test remediation for {txn_id}",
                runbook_citations=["reconciliation_runbook.md"],
            )
        }

    monkeypatch.setattr(agent_module, "investigate_node", fake_investigate)
    monkeypatch.setattr(agent_module, "synthesize_node", fake_synthesize)

    prefix = f"it-day14-{uuid4().hex[:8]}-"
    done_tid = f"{prefix}done"
    pending_tid = f"{prefix}pending"

    async def run_live_flow() -> None:
        pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
            conninfo=db_url,
            min_size=2,
            max_size=4,
            kwargs={"autocommit": True, "row_factory": dict_row},
            open=False,
        )
        await pool.open()
        monkeypatch.setattr(db_module, "_pool", pool)

        checkpointer = AsyncPostgresSaver(pool)
        await checkpointer.setup()

        try:
            # Pod #1: run one low-risk completed thread and one high-risk paused HITL thread
            graph_pod_1 = build_triage_graph(checkpointer=checkpointer)
            await graph_pod_1.ainvoke(
                {"messages": [HumanMessage(content="Verify settled TXN-901")]},
                config={"configurable": {"thread_id": done_tid}},
            )
            paused = await graph_pod_1.ainvoke(
                {"messages": [HumanMessage(content="Triage failed TXN-902")]},
                config={"configurable": {"thread_id": pending_tid}},
            )
            assert "__interrupt__" in paused

            # Pod #2: brand-new compiled graph sharing ONLY PostgreSQL (simulating pod restart)
            graph_pod_2 = build_triage_graph(checkpointer=checkpointer)

            # 1. Prove real Postgres advisory lock rejects concurrent acquisition on pending_tid
            async with db_module.acquire_thread_lock(pending_tid):
                with pytest.raises(db_module.ThreadLockConflictError):
                    async with db_module.acquire_thread_lock(pending_tid):
                        pass

            # 2. Lock is now released: prune expired test threads with a future cutoff
            prune_res = await db_module.prune_expired_threads(
                graph_pod_2,
                checkpointer,
                older_than=datetime.now(UTC) + timedelta(minutes=1),
                thread_id_prefix=prefix,
            )

            # 3. Completed done_tid is pruned; paused pending_tid is protected by skipped_pending
            assert done_tid in prune_res.pruned_thread_ids
            assert pending_tid not in prune_res.pruned_thread_ids
            assert prune_res.skipped_pending == 1

            done_snap = await graph_pod_2.aget_state({"configurable": {"thread_id": done_tid}})
            pending_snap = await graph_pod_2.aget_state(
                {"configurable": {"thread_id": pending_tid}}
            )
            assert not done_snap.values
            assert pending_snap.values

            # 4. Resume pending_tid on Pod #2 from Postgres checkpoints alone
            resumed = await graph_pod_2.ainvoke(
                Command(
                    resume={
                        "approved": True,
                        "reviewer": "vikas-oncall",
                        "notes": "Live PG verified",
                    }
                ),
                config={"configurable": {"thread_id": pending_tid}},
            )
            assert resumed["structured_response"].approval_status == "APPROVED"

        finally:
            await checkpointer.adelete_thread(done_tid)
            await checkpointer.adelete_thread(pending_tid)
            await pool.close()

    asyncio.run(run_live_flow())
