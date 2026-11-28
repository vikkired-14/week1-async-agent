import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from week1_async_agent.agent import TriageReport, triage_agent
from week1_async_agent.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

app = FastAPI(title="Week 1 Async AI Triage Service")

AGENT_TIMEOUT_SECONDS = settings.agent_timeout_seconds
STREAM_TIMEOUT_SECONDS = settings.stream_timeout_seconds
AGENT_RECURSION_LIMIT = settings.agent_recursion_limit


class TriageRequest(BaseModel):
    message: str = Field(min_length=5, max_length=4000)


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
    try:
        result = await asyncio.wait_for(
            triage_agent.ainvoke(
                {"messages": [{"role": "user", "content": payload.message}]},
                config={"recursion_limit": AGENT_RECURSION_LIMIT},
            ),
            timeout=settings.agent_timeout_seconds,
        )
    except TimeoutError as exc:
        logger.error("Triage request timed out after %.1fs", settings.agent_timeout_seconds)
        raise HTTPException(
            status_code=504, detail="Agent timed out while processing request."
        ) from exc
    except Exception as exc:
        logger.exception("Upstream triage agent failure")
        raise HTTPException(
            status_code=502, detail="Upstream AI triage service failed. Please retry."
        ) from exc
    return result["structured_response"]


@app.post("/v1/triage/stream")
async def triage_incident_stream(payload: TriageRequest) -> StreamingResponse:
    async def event_generator() -> AsyncIterator[str]:
        started_at = time.perf_counter()
        report_sent = False
        try:
            async with asyncio.timeout(STREAM_TIMEOUT_SECONDS):
                async for event in triage_agent.astream_events(
                    {"messages": [{"role": "user", "content": payload.message}]},
                    config={"recursion_limit": AGENT_RECURSION_LIMIT},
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
                            {
                                "tool": event["name"],
                                "output": output_text,
                            },
                        )
                    elif kind == "on_chat_model_stream":
                        chunk = event["data"].get("chunk")
                        content = getattr(chunk, "content", None)
                        if isinstance(content, str) and content:
                            yield format_sse("token", {"text": content})

                    elif kind == "on_chain_end" and not report_sent:
                        output = event["data"].get("output")
                        if isinstance(output, dict) and "structured_response" in output:
                            report = output["structured_response"]
                            report_data = (
                                report.model_dump() if hasattr(report, "model_dump") else report
                            )
                            yield format_sse("final_report", report_data)
                            report_sent = True

            latency_ms = int((time.perf_counter() - started_at) * 1000)
            yield format_sse("done", {"latency_ms": latency_ms})

        except TimeoutError:
            logger.warning("SSE stream timed out after %.1fs", STREAM_TIMEOUT_SECONDS)
            yield format_sse(
                "error",
                {
                    "code": "TIMEOUT",
                    "message": f"Stream exceeded {STREAM_TIMEOUT_SECONDS}s budget.",
                },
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
