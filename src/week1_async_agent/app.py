import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from week1_async_agent.agent import TriageReport, triage_agent
from week1_async_agent.audit import record_audit_log as record_triage_audit
from week1_async_agent.config import get_settings
from week1_async_agent.db import check_db_ready, close_db_pool, init_db_pool

logger = logging.getLogger(__name__)
settings = get_settings()

app = FastAPI(title="Week 1 Async AI Triage Service")

AGENT_TIMEOUT_SECONDS = settings.agent_timeout_seconds
STREAM_TIMEOUT_SECONDS = settings.stream_timeout_seconds
AGENT_RECURSION_LIMIT = settings.agent_recursion_limit


class TriageRequest(BaseModel):
    message: str = Field(min_length=5, max_length=4000)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    await init_db_pool()
    try:
        yield
    finally:
        await close_db_pool()


app = FastAPI(title="Week 1 Async AI Triage Service", lifespan=lifespan)


def format_sse(event: str, data: dict[str, Any]) -> str:
    """Format a Server-Sent Event frame according to the SSE spec."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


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
async def triage_incident(payload: TriageRequest) -> TriageReport:
    started_at = time.perf_counter()
    try:
        result = await asyncio.wait_for(
            triage_agent.ainvoke(
                {"messages": [{"role": "user", "content": payload.message}]},
                config={"recursion_limit": AGENT_RECURSION_LIMIT},
            ),
            timeout=settings.agent_timeout_seconds,
        )
    except TimeoutError as exc:
        latency_ms = int((time.perf_counter() - started_at) * 1000)
        await record_triage_audit(
            endpoint="/v1/triage",
            incident_message=payload.message,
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
            incident_message=payload.message,
            status="ERROR",
            latency_ms=latency_ms,
        )
        logger.exception("Upstream triage agent failure")
        raise HTTPException(
            status_code=502, detail="Upstream AI triage service failed. Please retry."
        ) from exc
    report: TriageReport = result["structured_response"]
    latency_ms = int((time.perf_counter() - started_at) * 1000)
    await record_triage_audit(
        endpoint="/v1/triage",
        incident_message=payload.message,
        status="SUCCESS",
        latency_ms=latency_ms,
        report=report,
    )
    return report


@app.post("/v1/triage/stream")
async def triage_incident_stream(payload: TriageRequest) -> StreamingResponse:
    async def event_generator() -> AsyncIterator[str]:
        started_at = time.perf_counter()
        final_report: TriageReport | None = None

        try:
            async with asyncio.timeout(settings.stream_timeout_seconds):
                async for event in triage_agent.astream_events(
                    {"messages": [{"role": "user", "content": payload.message}]},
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
                endpoint="/v1/triage/stream",
                incident_message=payload.message,
                status="SUCCESS",
                latency_ms=latency_ms,
                report=final_report,
            )
            yield format_sse("done", {"latency_ms": latency_ms, "audit_id": str(audit_id)})

        except TimeoutError:
            latency_ms = int((time.perf_counter() - started_at) * 1000)
            await record_triage_audit(
                endpoint="/v1/triage/stream",
                incident_message=payload.message,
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
                endpoint="/v1/triage/stream",
                incident_message=payload.message,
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


@app.get("/health/ready")
async def readiness_check(response: Response) -> dict[str, str]:
    if not await check_db_ready():
        response.status_code = 503
        return {"status": "not_ready", "database": "disconnected"}
    return {"status": "ready", "database": "connected"}
