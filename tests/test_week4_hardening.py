import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from week1_async_agent.config import Settings
from week1_async_agent.observability import RequestIdMiddleware
from week1_async_agent.security import MaxBodySizeMiddleware, require_internal_api_key


def test_internal_api_key_fail_closed_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "week1_async_agent.security.get_settings",
        lambda: Settings(internal_api_key=None),
    )
    app = FastAPI()

    @app.post("/internal", dependencies=[])
    def _route() -> dict[str, bool]:
        require_internal_api_key("anything")
        return {"ok": True}

    client = TestClient(app)
    resp = client.post("/internal")
    assert resp.status_code == 503


def test_internal_api_key_rejects_missing_or_wrong_and_accepts_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "week1_async_agent.security.get_settings",
        lambda: Settings(internal_api_key="super-secret"),
    )
    from fastapi import Depends

    app = FastAPI()

    @app.post("/internal", dependencies=[Depends(require_internal_api_key)])
    def _route() -> dict[str, bool]:
        return {"ok": True}

    client = TestClient(app)
    assert client.post("/internal").status_code == 403
    assert client.post("/internal", headers={"X-Internal-API-Key": "wrong"}).status_code == 403
    assert (
        client.post("/internal", headers={"X-Internal-API-Key": "super-secret"}).status_code == 200
    )


def test_max_body_size_middleware_rejects_oversized_with_request_id() -> None:
    app = FastAPI()
    app.add_middleware(MaxBodySizeMiddleware, max_bytes=64)
    app.add_middleware(RequestIdMiddleware)

    @app.post("/echo")
    async def _echo(payload: dict[str, str]) -> dict[str, str]:
        return payload

    client = TestClient(app)

    ok_resp = client.post("/echo", json={"msg": "short"})
    assert ok_resp.status_code == 200

    big_resp = client.post(
        "/echo",
        json={"msg": "x" * 200},
        headers={"X-Request-ID": "req-too-big"},
    )
    assert big_resp.status_code == 413
    assert big_resp.headers["x-request-id"] == "req-too-big"
    assert "64 bytes" in big_resp.json()["detail"]
