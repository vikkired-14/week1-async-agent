from pathlib import Path
from typing import Any

import pytest
from week1_async_agent.migrate import discover_sql_migrations, run_migrations


def test_discover_sql_migrations_returns_sorted_sql_only(tmp_path: Path) -> None:
    (tmp_path / "02-audit.sql").write_text("SELECT 2;", encoding="utf-8")
    (tmp_path / "01-init.sql").write_text("SELECT 1;", encoding="utf-8")
    (tmp_path / "notes.md").write_text("# ignore me", encoding="utf-8")

    files = discover_sql_migrations(tmp_path)
    assert [f.name for f in files] == ["01-init.sql", "02-audit.sql"]


@pytest.mark.asyncio
async def test_run_migrations_executes_sql_in_order_then_checkpointer_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "02-second.sql").write_text("CREATE TABLE IF NOT EXISTS b ();", encoding="utf-8")
    (tmp_path / "01-first.sql").write_text("CREATE TABLE IF NOT EXISTS a ();", encoding="utf-8")

    events: list[str] = []

    class FakeConn:
        async def __aenter__(self) -> "FakeConn":
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def execute(self, sql: str) -> None:
            events.append(f"sql:{sql}")

    async def fake_connect(url: str, *, autocommit: bool = False) -> FakeConn:
        assert autocommit is True
        return FakeConn()

    class FakeSaver:
        def __init__(self, conn: Any) -> None:
            self.conn = conn

        async def setup(self) -> None:
            events.append("checkpointer:setup")

    monkeypatch.setattr("week1_async_agent.migrate.psycopg.AsyncConnection.connect", fake_connect)
    monkeypatch.setattr("week1_async_agent.migrate.AsyncPostgresSaver", FakeSaver)

    applied = await run_migrations("postgresql://fake", sql_dir=tmp_path)
    assert applied == ["01-first.sql", "02-second.sql", "langgraph:checkpointer"]
    assert events == [
        "sql:CREATE TABLE IF NOT EXISTS a ();",
        "sql:CREATE TABLE IF NOT EXISTS b ();",
        "checkpointer:setup",
    ]
