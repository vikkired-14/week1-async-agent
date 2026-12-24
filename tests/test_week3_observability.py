import logging
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from week1_async_agent.observability import (
    RequestContextFilter,
    RequestIdMiddleware,
    request_id_var,
    thread_id_var,
    timed_node,
)


def test_request_id_middleware_echoes_and_generates_and_resets() -> None:
    app = FastAPI()
    app.add_middleware(RequestIdMiddleware)

    @app.get("/ping")
    async def ping() -> dict[str, str]:
        return {"request_id": request_id_var.get()}

    client = TestClient(app)

    res_echo = client.get("/ping", headers={"X-Request-ID": "req-abc-123"})
    assert res_echo.status_code == 200
    assert res_echo.headers["x-request-id"] == "req-abc-123"
    assert res_echo.json() == {"request_id": "req-abc-123"}

    res_gen = client.get("/ping")
    assert res_gen.status_code == 200
    generated_id = res_gen.headers["x-request-id"]
    assert generated_id and generated_id != "-"
    assert res_gen.json() == {"request_id": generated_id}

    # ContextVar must reset after the request finishes
    assert request_id_var.get() == "-"


def test_request_context_filter_injects_contextvars() -> None:
    req_tok = request_id_var.set("req-42")
    thr_tok = thread_id_var.set("thr-99")
    try:
        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="hello",
            args=(),
            exc_info=None,
        )
        assert RequestContextFilter().filter(record) is True
        assert record.__dict__["request_id"] == "req-42"
        assert record.__dict__["thread_id"] == "thr-99"
    finally:
        thread_id_var.reset(thr_tok)
        request_id_var.reset(req_tok)


@pytest.mark.asyncio
async def test_timed_node_logs_latency_and_propagates_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def ok_node(state: dict[str, Any]) -> dict[str, Any]:
        return {"seen": state["x"]}

    async def bad_node(state: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("boom")

    wrapped_ok = timed_node("fake_ok", ok_node)
    wrapped_bad = timed_node("fake_bad", bad_node)

    with caplog.at_level(logging.INFO, logger="week1_async_agent.observability"):
        assert await wrapped_ok({"x": 7}) == {"seen": 7}
        with pytest.raises(RuntimeError, match="boom"):
            await wrapped_bad({})

    assert "node=fake_ok status=ok latency_ms=" in caplog.text
    assert "node=fake_bad status=error latency_ms=" in caplog.text
