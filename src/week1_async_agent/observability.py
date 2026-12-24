import logging
import time
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from functools import wraps
from typing import Any
from uuid import uuid4

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger(__name__)

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")
thread_id_var: ContextVar[str] = ContextVar("thread_id", default="-")


class RequestContextFilter(logging.Filter):
    """Attach active request_id and thread_id from ContextVars onto every LogRecord."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        record.thread_id = thread_id_var.get()
        return True


def configure_logging(level: int = logging.INFO) -> None:
    """Configure app logging with correlation IDs (safe to call once at startup)."""
    root = logging.getLogger()
    if not root.handlers:
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(
            logging.Formatter(
                "%(levelname)s:     %(name)s | req=%(request_id)s "
                "thread=%(thread_id)s | %(message)s"
            )
        )
        root.addHandler(stream_handler)
        root.setLevel(level)

    context_filter = RequestContextFilter()
    for handler in root.handlers:
        if not any(isinstance(f, RequestContextFilter) for f in handler.filters):
            handler.addFilter(context_filter)

    logging.getLogger("week1_async_agent").setLevel(level)
    logging.getLogger("httpx").setLevel(logging.WARNING)


class RequestIdMiddleware:
    """Pure ASGI middleware that propagates/generates X-Request-ID safely for SSE & JSON."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        incoming = Headers(scope=scope).get("x-request-id")
        req_id = incoming.strip() if incoming and incoming.strip() else str(uuid4())
        token = request_id_var.set(req_id)

        async def send_with_request_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(raw=message["headers"])
                headers["X-Request-ID"] = req_id
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        finally:
            request_id_var.reset(token)


def timed_node(
    node_name: str,
    node_fn: Callable[..., Awaitable[Any]],
) -> Callable[..., Awaitable[Any]]:
    """Wrap an async LangGraph node to log wall-clock latency without swallowing errors."""

    @wraps(node_fn)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        status = "ok"
        started = time.perf_counter()
        try:
            return await node_fn(*args, **kwargs)
        except BaseException as exc:
            status = "interrupted" if type(exc).__name__ == "GraphInterrupt" else "error"
            raise
        finally:
            elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
            logger.info(
                "Node latency | node=%s status=%s latency_ms=%.1f",
                node_name,
                status,
                elapsed_ms,
            )

    return wrapper
