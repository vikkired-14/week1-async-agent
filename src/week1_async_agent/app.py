import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Annotated, Any, Literal
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Query, Response
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, BaseMessage
from langgraph.types import Command
from pydantic import BaseModel, Field

from week1_async_agent.agent import TriageReport, get_active_agent, triage_agent
from week1_async_agent.approval_sla import (
    PendingApprovalItem,
    sweep_pending_approvals,
)
from week1_async_agent.audit import record_audit_log as record_triage_audit
from week1_async_agent.config import get_settings
from week1_async_agent.context_control import TokenUsage, extract_token_usage
from week1_async_agent.db import (
    ThreadLockConflictError,
    acquire_thread_lock,
    check_db_ready,
    close_db_pool,
    get_db_pool,
    init_db_pool,
    list_open_pending_approvals,
    mark_approval_escalated,
    mark_approval_resolved,
    upsert_pending_approval,
)
from week1_async_agent.guardrails import (
    detect_prompt_injection,
    redact_pii,
    wrap_untrusted_text,
)
from week1_async_agent.observability import (
    RequestIdMiddleware,
    configure_logging,
    thread_id_var,
)
from week1_async_agent.rag.retriever import hybrid_search_runbooks
from week1_async_agent.security import MaxBodySizeMiddleware, require_internal_api_key

configure_logging()
logger = logging.getLogger(__name__)
settings = get_settings()

AGENT_TIMEOUT_SECONDS = settings.agent_timeout_seconds
STREAM_TIMEOUT_SECONDS = settings.stream_timeout_seconds
AGENT_RECURSION_LIMIT = settings.agent_recursion_limit


class TriageRequest(BaseModel):
    thread_id: str | None = Field(
        default=None, description="Existing incident thread ID for multi-turn follow-ups."
    )
    message: str = Field(min_length=5, max_length=4000)


class CheckpointSummary(BaseModel):
    checkpoint_id: str | None = None
    parent_checkpoint_id: str | None = None
    step: int | None = None
    source: str | None = None
    created_at: str | None = None
    next_nodes: list[str] = Field(default_factory=list)
    has_pending_interrupt: bool = False
    approval_status: str | None = None


class ThreadHistoryResponse(BaseModel):
    thread_id: str
    total_returned: int
    checkpoints: list[CheckpointSummary]


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    await init_db_pool()
    try:
        yield
    finally:
        await close_db_pool()


app = FastAPI(title="Week 1 Async AI Triage Service", lifespan=lifespan)
app.add_middleware(MaxBodySizeMiddleware, max_bytes=settings.max_request_body_bytes)
app.add_middleware(RequestIdMiddleware)


class ApprovalRequest(BaseModel):
    approved: bool = Field(description="True to approve remediation, False to reject")
    reviewer: str = Field(min_length=2, max_length=100, description="On-call engineer name or ID")
    notes: str = Field(default="", max_length=1000, description="Optional sign-off notes")


class ThreadStateResponse(BaseModel):
    thread_id: str
    checkpoint_id: str | None = None
    status: Literal["PENDING_APPROVAL", "COMPLETED", "IN_PROGRESS"]
    next_nodes: list[str] = Field(default_factory=list)
    pending_interrupt: dict[str, Any] | None = None
    report: TriageReport | None = None


def _extract_pending_interrupt(snapshot: Any) -> dict[str, Any] | None:
    """Return the first pending interrupt payload from a LangGraph StateSnapshot, if any."""
    for task in getattr(snapshot, "tasks", ()) or ():
        for intr in getattr(task, "interrupts", ()) or ():
            value = getattr(intr, "value", intr)
            return value if isinstance(value, dict) else {"detail": value}
    return None


def format_sse(event: str, data: dict[str, Any]) -> str:
    """Format a Server-Sent Event frame according to the SSE spec."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _format_sse_event(event: str, data: dict[str, Any]) -> str:
    """Format a named Server-Sent Event frame with a JSON payload."""
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def _extract_interrupt_from_chunk(raw_interrupts: Any) -> dict[str, Any]:
    """Unwrap the first Interrupt object from a LangGraph astream '__interrupt__' chunk."""
    items = raw_interrupts if isinstance(raw_interrupts, (list, tuple)) else [raw_interrupts]
    for intr in items:
        value = getattr(intr, "value", intr)
        return value if isinstance(value, dict) else {"detail": value}
    return {"detail": "Human approval required"}


def _summarize_node_update(node_name: str, node_output: Any) -> dict[str, Any]:
    """Build a compact UI-friendly progress payload for a completed LangGraph node."""
    summary: dict[str, Any] = {"node": node_name}
    if not isinstance(node_output, dict):
        return summary

    if node_name == "tools":
        messages = node_output.get("messages") or []
        summary["tools_executed"] = [
            getattr(msg, "name", "tool") for msg in messages if getattr(msg, "name", None)
        ]
    elif node_name == "policy_check":
        summary["requires_approval"] = bool(node_output.get("requires_approval", False))
        report = node_output.get("structured_response")
        if report is not None:
            summary["severity"] = report.severity
            summary["approval_status"] = report.approval_status
    elif node_name == "synthesize":
        report = node_output.get("structured_response")
        if report is not None:
            summary["transaction_id"] = report.transaction_id

    return summary


@app.get("/health")
async def health_check() -> dict[str, Any]:
    return {
        "status": "ok",
        "primary_model": settings.primary_model,
        "fallback_model": settings.fallback_model,
        "agent_timeout_seconds": settings.agent_timeout_seconds,
        "stream_timeout_seconds": settings.stream_timeout_seconds,
        "agent_recursion_limit": settings.agent_recursion_limit,
    }


@app.post("/v1/triage", response_model=TriageReport)
async def triage_incident(payload: TriageRequest, response: Response) -> TriageReport:
    started_at = time.perf_counter()
    active_thread_id = payload.thread_id or str(uuid4())
    response.headers["X-Thread-ID"] = active_thread_id
    thread_token = thread_id_var.set(active_thread_id)
    try:
        safe_message, wrapped_message = _prepare_guardrailed_message(
            payload.message, thread_id=active_thread_id
        )
        agent = get_active_agent()
        prev_msg_count = 0
        try:
            async with acquire_thread_lock(active_thread_id):
                if payload.thread_id and getattr(agent, "checkpointer", None) is not None:
                    prev_snapshot = await agent.aget_state(
                        {"configurable": {"thread_id": active_thread_id}}
                    )
                    prev_msg_count = (
                        len(prev_snapshot.values.get("messages", [])) if prev_snapshot.values else 0
                    )

                result = await asyncio.wait_for(
                    agent.ainvoke(
                        {"messages": [{"role": "user", "content": wrapped_message}]},
                        config={
                            "recursion_limit": settings.agent_recursion_limit,
                            "configurable": {"thread_id": active_thread_id},
                        },
                    ),
                    timeout=settings.agent_timeout_seconds,
                )
        except ThreadLockConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except TimeoutError as exc:
            latency_ms = int((time.perf_counter() - started_at) * 1000)
            await record_triage_audit(
                endpoint="/v1/triage",
                incident_message=safe_message,
                status="TIMEOUT",
                latency_ms=latency_ms,
            )
            logger.error("Triage request timed out after %.1fs", settings.agent_timeout_seconds)
            raise HTTPException(
                status_code=504, detail="Agent timed out while processing request."
            ) from exc
        except Exception as exc:
            latency_ms = int((time.perf_counter() - started_at) * 1000)
            await record_triage_audit(
                endpoint="/v1/triage",
                incident_message=safe_message,
                status="ERROR",
                latency_ms=latency_ms,
            )
            logger.exception("Upstream triage agent failure")
            raise HTTPException(
                status_code=502, detail="Upstream AI triage service failed. Please retry."
            ) from exc

        report: TriageReport = result["structured_response"]
        report.thread_id = active_thread_id

        turn_messages = list(result.get("messages") or [])[prev_msg_count:]
        synthesis_usage = result.get("synthesis_usage")
        if isinstance(synthesis_usage, dict):
            turn_messages.append(
                AIMessage(
                    content="",
                    usage_metadata={
                        "input_tokens": int(synthesis_usage.get("input_tokens", 0)),
                        "output_tokens": int(synthesis_usage.get("output_tokens", 0)),
                        "total_tokens": int(synthesis_usage.get("total_tokens", 0)),
                    },
                )
            )
        _log_turn_token_usage(active_thread_id, turn_messages)

        latency_ms = int((time.perf_counter() - started_at) * 1000)
        is_interrupted = bool(result.get("__interrupt__"))
        audit_status = "INTERRUPTED" if is_interrupted else "SUCCESS"
        if is_interrupted:
            response.status_code = 202
            await upsert_pending_approval(
                thread_id=active_thread_id,
                transaction_id=report.transaction_id,
                severity=report.severity,
            )
        await record_triage_audit(
            endpoint="/v1/triage",
            incident_message=safe_message,
            status=audit_status,
            latency_ms=latency_ms,
            report=report,
        )
        return report
    finally:
        thread_id_var.reset(thread_token)


@app.post("/v1/triage/stream/legacy")
async def triage_incident_stream(payload: TriageRequest) -> StreamingResponse:
    safe_message, wrapped_message = _prepare_guardrailed_message(
        payload.message, thread_id="legacy-stream"
    )

    async def event_generator() -> AsyncIterator[str]:
        started_at = time.perf_counter()
        final_report: TriageReport | None = None
        try:
            async with asyncio.timeout(settings.stream_timeout_seconds):
                async for event in triage_agent.astream_events(
                    {"messages": [{"role": "user", "content": wrapped_message}]},
                    config={"recursion_limit": settings.agent_recursion_limit},
                    version="v2",
                ):
                    kind = event["event"]

                    if kind == "on_tool_start":
                        yield format_sse(
                            "tool_start",
                            {
                                "tool": event["name"],
                                "input": event["data"].get("input"),
                            },
                        )

                    elif kind == "on_tool_end":
                        raw_output = event["data"].get("output")
                        output_text = (
                            raw_output.content
                            if hasattr(raw_output, "content")
                            else str(raw_output)
                        )
                        yield format_sse(
                            "tool_end",
                            {"tool": event["name"], "output": output_text},
                        )

                    elif kind == "on_chat_model_stream":
                        chunk = event["data"].get("chunk")
                        content = getattr(chunk, "content", None)
                        if isinstance(content, str) and content:
                            yield format_sse("token", {"text": content})

                    elif kind == "on_chain_end" and final_report is None:
                        output = event["data"].get("output")
                        if isinstance(output, dict) and "structured_response" in output:
                            raw_report = output["structured_response"]
                            final_report = (
                                raw_report
                                if isinstance(raw_report, TriageReport)
                                else TriageReport.model_validate(raw_report)
                            )
                            yield format_sse("final_report", final_report.model_dump())

            latency_ms = int((time.perf_counter() - started_at) * 1000)
            audit_id = await record_triage_audit(
                endpoint="/v1/triage/stream/legacy",
                incident_message=safe_message,
                status="SUCCESS",
                latency_ms=latency_ms,
                report=final_report,
            )
            yield format_sse("done", {"latency_ms": latency_ms, "audit_id": str(audit_id)})

        except TimeoutError:
            latency_ms = int((time.perf_counter() - started_at) * 1000)
            await record_triage_audit(
                endpoint="/v1/triage/stream/legacy",
                incident_message=safe_message,
                status="TIMEOUT",
                latency_ms=latency_ms,
            )
            logger.warning("SSE stream timed out after %.1fs", settings.stream_timeout_seconds)
            yield format_sse(
                "error",
                {
                    "code": "TIMEOUT",
                    "message": f"Stream exceeded {settings.stream_timeout_seconds}s budget.",
                },
            )
        except asyncio.CancelledError:
            logger.info("Client disconnected from SSE stream")
            raise
        except Exception:
            latency_ms = int((time.perf_counter() - started_at) * 1000)
            await record_triage_audit(
                endpoint="/v1/triage/stream/legacy",
                incident_message=safe_message,
                status="ERROR",
                latency_ms=latency_ms,
            )
            logger.exception("Unhandled error during SSE triage stream")
            yield format_sse(
                "error",
                {"code": "UPSTREAM_ERROR", "message": "Triage stream failed unexpectedly."},
            )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/ready")
async def readiness_check(response: Response) -> dict[str, str]:
    if not await check_db_ready():
        response.status_code = 503
        return {"status": "not_ready", "database": "disconnected"}
    return {"status": "ready", "database": "connected"}


@app.post("/v1/triage/{thread_id}/approve", response_model=TriageReport)
async def approve_triage(thread_id: str, payload: ApprovalRequest) -> TriageReport:
    started_at = time.perf_counter()
    safe_reviewer, _ = _prepare_guardrailed_message(payload.reviewer, thread_id=thread_id)
    safe_notes, _ = _prepare_guardrailed_message(payload.notes, thread_id=thread_id)
    safe_decision = {
        "approved": payload.approved,
        "reviewer": safe_reviewer,
        "notes": safe_notes,
    }
    agent = get_active_agent()
    thread_token = thread_id_var.set(thread_id)
    try:
        try:
            async with acquire_thread_lock(thread_id):
                snapshot = await agent.aget_state({"configurable": {"thread_id": thread_id}})
                if not snapshot.values and not snapshot.created_at:
                    raise HTTPException(
                        status_code=404, detail=f"No active triage thread found for ID {thread_id}"
                    )
                pending = _extract_pending_interrupt(snapshot)
                if pending is None:
                    raise HTTPException(
                        status_code=409,
                        detail=f"No pending approval interrupt found for thread {thread_id}",
                    )
                result = await asyncio.wait_for(
                    agent.ainvoke(
                        Command(resume=safe_decision),
                        config={
                            "recursion_limit": settings.agent_recursion_limit,
                            "configurable": {"thread_id": thread_id},
                        },
                    ),
                    timeout=settings.agent_timeout_seconds,
                )
        except HTTPException:
            raise
        except ThreadLockConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except TimeoutError as exc:
            logger.warning("Approval resume timed out for thread %s", thread_id)
            raise HTTPException(status_code=504, detail="Approval resume timed out.") from exc
        except Exception as exc:
            logger.exception("Failed to resume paused thread %s", thread_id)
            raise HTTPException(
                status_code=502,
                detail="Failed to resume paused triage thread.",
            ) from exc

        report: TriageReport = result["structured_response"]
        report.thread_id = thread_id
        latency_ms = int((time.perf_counter() - started_at) * 1000)
        audit_message = f"Reviewer={safe_reviewer} approved={payload.approved}: {safe_notes}"
        await mark_approval_resolved(thread_id, report.approval_status)
        await record_triage_audit(
            endpoint=f"/v1/triage/{thread_id}/approve",
            incident_message=audit_message,
            status=report.approval_status,
            latency_ms=latency_ms,
            report=report,
        )
        return report
    finally:
        thread_id_var.reset(thread_token)


@app.get("/v1/triage/{thread_id}", response_model=ThreadStateResponse)
async def get_triage_thread_state(thread_id: str) -> ThreadStateResponse:
    agent = get_active_agent()
    snapshot = await agent.aget_state({"configurable": {"thread_id": thread_id}})
    if not snapshot.values and not snapshot.created_at:
        raise HTTPException(
            status_code=404,
            detail=f"No active triage thread found for ID {thread_id}",
        )
    pending = _extract_pending_interrupt(snapshot)
    status: Literal["PENDING_APPROVAL", "COMPLETED", "IN_PROGRESS"]
    if pending is not None:
        status = "PENDING_APPROVAL"
    elif snapshot.next:
        status = "IN_PROGRESS"
    else:
        status = "COMPLETED"
    checkpoint_id = snapshot.config.get("configurable", {}).get("checkpoint_id")
    report = snapshot.values.get("structured_response") if snapshot.values else None
    return ThreadStateResponse(
        thread_id=thread_id,
        checkpoint_id=checkpoint_id,
        status=status,
        next_nodes=list(snapshot.next) or [],
        pending_interrupt=pending,
        report=report,
    )


@app.post("/v1/triage/stream")
async def stream_triage_incident(payload: TriageRequest) -> StreamingResponse:
    started_at = time.perf_counter()
    active_thread_id = payload.thread_id or str(uuid4())
    safe_message, wrapped_message = _prepare_guardrailed_message(
        payload.message, thread_id=active_thread_id
    )
    agent = get_active_agent()

    async def event_stream() -> AsyncIterator[str]:
        thread_token = thread_id_var.set(active_thread_id)
        latest_report: TriageReport | None = None
        interrupted = False
        audit_status = "SUCCESS"
        turn_messages: list[BaseMessage] = []
        # Emit thread_started at t=0ms so clients know the thread_id even if the stream drops
        yield _format_sse_event("thread_started", {"thread_id": active_thread_id})

        try:
            async with acquire_thread_lock(active_thread_id):
                async with asyncio.timeout(settings.agent_timeout_seconds):
                    async for chunk in agent.astream(
                        {"messages": [{"role": "user", "content": wrapped_message}]},
                        config={
                            "recursion_limit": settings.agent_recursion_limit,
                            "configurable": {"thread_id": active_thread_id},
                        },
                        stream_mode="updates",
                    ):
                        if "__interrupt__" in chunk:
                            interrupted = True
                            audit_status = "PENDING_APPROVAL"
                            interrupt_payload = _extract_interrupt_from_chunk(
                                chunk["__interrupt__"]
                            )
                            yield _format_sse_event(
                                "approval_required",
                                {
                                    "thread_id": active_thread_id,
                                    "interrupt": interrupt_payload,
                                    "report": latest_report.model_dump() if latest_report else None,
                                },
                            )
                            continue
                        else:
                            for node_name, node_output in chunk.items():
                                if isinstance(node_output, dict):
                                    new_msgs = node_output.get("messages")
                                    if isinstance(new_msgs, list):
                                        turn_messages.extend(
                                            msg for msg in new_msgs if isinstance(msg, BaseMessage)
                                        )
                                    elif isinstance(new_msgs, BaseMessage):
                                        turn_messages.append(new_msgs)
                                    synthesis_usage = node_output.get("synthesis_usage")
                                    if isinstance(synthesis_usage, dict):
                                        turn_messages.append(
                                            AIMessage(
                                                content="",
                                                usage_metadata={
                                                    "input_tokens": int(
                                                        synthesis_usage.get("input_tokens", 0)
                                                    ),
                                                    "output_tokens": int(
                                                        synthesis_usage.get("output_tokens", 0)
                                                    ),
                                                    "total_tokens": int(
                                                        synthesis_usage.get("total_tokens", 0)
                                                    ),
                                                },
                                            )
                                        )
                                    raw_report = node_output.get("structured_response")
                                    if raw_report is not None:
                                        latest_report = (
                                            raw_report
                                            if isinstance(raw_report, TriageReport)
                                            else TriageReport.model_validate(raw_report)
                                        )
                                        latest_report.thread_id = active_thread_id
                                yield _format_sse_event(
                                    "node_update", _summarize_node_update(node_name, node_output)
                                )
                if not interrupted:
                    yield _format_sse_event(
                        "completed",
                        {
                            "thread_id": active_thread_id,
                            "report": latest_report.model_dump() if latest_report else None,
                        },
                    )
        except TimeoutError:
            audit_status = "TIMEOUT"
            logger.warning("Streaming triage timed out for thread %s", active_thread_id)
            yield _format_sse_event(
                "error", {"thread_id": active_thread_id, "detail": "Streaming triage timed out"}
            )
        except ThreadLockConflictError as exc:
            audit_status = "CONFLICT"
            yield _format_sse_event(
                "error",
                {"thread_id": active_thread_id, "detail": str(exc)},
            )
        except Exception:
            audit_status = "ERROR"
            logger.exception("Streaming triage failed for thread %s", active_thread_id)
            yield _format_sse_event(
                "error",
                {
                    "thread_id": active_thread_id,
                    "detail": "Streaming triage failed unexpectedly",
                },
            )
        finally:
            _log_turn_token_usage(active_thread_id, turn_messages)
            latency_ms = int((time.perf_counter() - started_at) * 1000)
            if interrupted and latest_report is not None:
                await upsert_pending_approval(
                    thread_id=active_thread_id,
                    transaction_id=latest_report.transaction_id,
                    severity=latest_report.severity,
                )
            await record_triage_audit(
                endpoint="/v1/triage/stream",
                incident_message=safe_message,
                status=audit_status,
                latency_ms=latency_ms,
                report=latest_report,
            )
            thread_id_var.reset(thread_token)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "X-Thread-ID": active_thread_id,
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


def _snapshot_to_checkpoint_summary(snapshot: Any) -> CheckpointSummary:
    """Convert a LangGraph StateSnapshot into a compact audit/time-travel summary."""
    cfg = snapshot.config.get("configurable", {}) if getattr(snapshot, "config", None) else {}
    parent_cfg = (
        snapshot.parent_config.get("configurable", {})
        if getattr(snapshot, "parent_config", None)
        else {}
    )
    metadata = getattr(snapshot, "metadata", None) or {}
    values = getattr(snapshot, "values", None) or {}
    report = values.get("structured_response")
    approval_status: str | None = None
    if report is not None:
        approval_status = getattr(report, "approval_status", None)

    return CheckpointSummary(
        checkpoint_id=cfg.get("checkpoint_id"),
        parent_checkpoint_id=parent_cfg.get("checkpoint_id"),
        step=metadata.get("step"),
        source=metadata.get("source"),
        created_at=getattr(snapshot, "created_at", None),
        next_nodes=list(getattr(snapshot, "next", ()) or ()),
        has_pending_interrupt=_extract_pending_interrupt(snapshot) is not None,
        approval_status=approval_status,
    )


@app.get("/v1/triage/{thread_id}/history", response_model=ThreadHistoryResponse)
async def get_triage_thread_history(
    thread_id: str,
    limit: int = Query(default=20, ge=1, le=100),
) -> ThreadHistoryResponse:
    agent = get_active_agent()
    checkpoints: list[CheckpointSummary] = []

    async for snapshot in agent.aget_state_history(
        {"configurable": {"thread_id": thread_id}}, limit=limit
    ):
        checkpoints.append(_snapshot_to_checkpoint_summary(snapshot))
    if not checkpoints:
        raise HTTPException(
            status_code=404,
            detail=f"No triage history found for thread ID {thread_id}",
        )
    return ThreadHistoryResponse(
        thread_id=thread_id,
        total_returned=len(checkpoints),
        checkpoints=checkpoints,
    )


@app.get(
    "/v1/debug/search", include_in_schema=True, dependencies=[Depends(require_internal_api_key)]
)
async def debug_search_runbooks(
    q: Annotated[str, Query(min_length=1, max_length=500)],
    k: Annotated[int, Query(ge=1, le=10)] = 3,
) -> dict[str, object]:
    rows = await hybrid_search_runbooks(q, top_k=k, pool=get_db_pool())
    sources = [str(row["doc_id"]) for row in rows]
    hits = [
        {
            "doc_id": row["doc_id"],
            "section_title": row["section_title"],
            "error_codes": row.get("error_codes") or [],
            "content": row["content"],
        }
        for row in rows
    ]
    return {"query": q, "k": k, "sources": sources, "hits": hits}


def _prepare_guardrailed_message(raw_text: str, *, thread_id: str) -> tuple[str, str]:
    """Return (audit_safe_text, llm_wrapped_text) for incoming user text."""
    redacted = redact_pii(raw_text)
    if redacted.counts:
        logger.info("Redacted PII for thread %s: %s", thread_id, redacted.counts)
    flags = detect_prompt_injection(redacted.text)
    if flags:
        logger.warning(
            "Prompt injection pattern(s) detected for thread %s: %s",
            thread_id,
            flags,
        )
    wrapped = wrap_untrusted_text("user_incident", redacted.text)
    return redacted.text, wrapped


def _log_turn_token_usage(thread_id: str, messages: list[BaseMessage]) -> TokenUsage:
    usage = extract_token_usage(
        messages,
        input_cost_per_million=settings.llm_input_cost_per_million,
        output_cost_per_million=settings.llm_output_cost_per_million,
    )
    logger.info(
        "Token usage | thread_id=%s in=%d out=%d total=%d est_usd=%.6f",
        thread_id,
        usage.input_tokens,
        usage.output_tokens,
        usage.total_tokens,
        usage.estimated_cost_usd,
    )
    return usage


@app.post("/v1/internal/sla/sweep", dependencies=[Depends(require_internal_api_key)])
async def trigger_approval_sla_sweep(
    escalate_after_seconds: float | None = Query(default=None, gt=0),
    expire_after_seconds: float | None = Query(default=None, gt=0),
    limit: int = Query(default=100, ge=1, le=500),
) -> dict[str, Any]:
    escalate_sec = (
        escalate_after_seconds
        if escalate_after_seconds is not None
        else settings.approval_escalate_after_seconds
    )
    expire_sec = (
        expire_after_seconds
        if expire_after_seconds is not None
        else settings.approval_expire_after_seconds
    )
    if not 0 < escalate_sec < expire_sec:
        raise HTTPException(
            status_code=422,
            detail="Must satisfy 0 < escalate_after_seconds < expire_after_seconds",
        )

    rows = await list_open_pending_approvals(limit=limit)
    items = [
        PendingApprovalItem(
            thread_id=str(row["thread_id"]),
            transaction_id=str(row["transaction_id"]),
            severity=str(row["severity"]),
            created_at=row["created_at"].astimezone(UTC),
            escalated=bool(row["escalated"]),
        )
        for row in rows
    ]
    agent = get_active_agent()

    async def escalate_fn(item: PendingApprovalItem) -> bool:
        thread_token = thread_id_var.set(item.thread_id)
        try:
            async with acquire_thread_lock(item.thread_id):
                snapshot = await agent.aget_state({"configurable": {"thread_id": item.thread_id}})
                if _extract_pending_interrupt(snapshot) is None:
                    await mark_approval_resolved(item.thread_id, "ALREADY_RESOLVED")
                    return False
                logger.warning(
                    "SLA escalation dispatched | key=escalate-%s txn=%s severity=%s",
                    item.thread_id,
                    item.transaction_id,
                    item.severity,
                )
                await mark_approval_escalated(item.thread_id)
                return True
        except ThreadLockConflictError:
            return False
        finally:
            thread_id_var.reset(thread_token)

    async def expire_fn(item: PendingApprovalItem) -> bool:
        thread_token = thread_id_var.set(item.thread_id)
        started_at = time.perf_counter()
        try:
            async with acquire_thread_lock(item.thread_id):
                snapshot = await agent.aget_state({"configurable": {"thread_id": item.thread_id}})
                if _extract_pending_interrupt(snapshot) is None:
                    await mark_approval_resolved(item.thread_id, "ALREADY_RESOLVED")
                    return False

                result = await asyncio.wait_for(
                    agent.ainvoke(
                        Command(
                            resume={
                                "approved": False,
                                "reviewer": "sla-sweeper",
                                "notes": "Approval SLA expired (fail-closed).",
                            }
                        ),
                        config={
                            "recursion_limit": settings.agent_recursion_limit,
                            "configurable": {"thread_id": item.thread_id},
                        },
                    ),
                    timeout=settings.agent_timeout_seconds,
                )
                report: TriageReport = result["structured_response"]
                report.thread_id = item.thread_id
                await mark_approval_resolved(item.thread_id, "SLA_EXPIRED")
                latency_ms = int((time.perf_counter() - started_at) * 1000)
                await record_triage_audit(
                    endpoint="/v1/internal/sla/sweep",
                    incident_message=(
                        f"SLA expired for txn={item.transaction_id}: fail-closed REJECTED"
                    ),
                    status="SLA_EXPIRED",
                    latency_ms=latency_ms,
                    report=report,
                )
                return True
        except ThreadLockConflictError:
            return False
        finally:
            thread_id_var.reset(thread_token)

    summary = await sweep_pending_approvals(
        items,
        now=datetime.now(UTC),
        escalate_after_seconds=escalate_sec,
        expire_after_seconds=expire_sec,
        escalate_fn=escalate_fn,
        expire_fn=expire_fn,
    )
    return asdict(summary)
