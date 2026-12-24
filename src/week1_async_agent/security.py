import json
import secrets

from fastapi import Header, HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from week1_async_agent.config import get_settings


class _PayloadTooLargeError(Exception):
    """Internal signal raised when streamed request bytes exceed the configured cap."""


def require_internal_api_key(
    x_internal_api_key: str | None = Header(default=None, alias="X-Internal-API-Key"),
) -> None:
    """Fail-closed dependency guarding /v1/internal/* and debug routes."""
    expected = get_settings().internal_api_key
    if not expected:
        raise HTTPException(status_code=503, detail="Internal API key not configured")
    if not x_internal_api_key or not secrets.compare_digest(x_internal_api_key, expected):
        raise HTTPException(status_code=403, detail="Invalid internal API key")


async def _send_413(send: Send, max_bytes: int) -> None:
    body = json.dumps({"detail": f"Request body exceeds limit of {max_bytes} bytes"}).encode(
        "utf-8"
    )
    await send(
        {
            "type": "http.response.start",
            "status": 413,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


class MaxBodySizeMiddleware:
    """Pure ASGI middleware rejecting HTTP request bodies above max_bytes with 413."""

    def __init__(self, app: ASGIApp, *, max_bytes: int = 65_536) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        # Fast-fail when Content-Length is provided
        for key, value in scope.get("headers", ()):
            if key.lower() == b"content-length":
                try:
                    if int(value.decode("ascii")) > self.max_bytes:
                        await _send_413(send, self.max_bytes)
                        return
                except ValueError:
                    pass
                break

        bytes_seen = 0
        response_started = False

        async def tracked_send(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        async def limited_receive() -> Message:
            nonlocal bytes_seen
            message = await receive()
            if message["type"] == "http.request":
                bytes_seen += len(message.get("body", b""))
                if bytes_seen > self.max_bytes:
                    raise _PayloadTooLargeError
            return message

        try:
            await self.app(scope, limited_receive, tracked_send)
        except _PayloadTooLargeError:
            if not response_started:
                await _send_413(send, self.max_bytes)
