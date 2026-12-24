import asyncio
import logging
from pathlib import Path
from typing import Any, cast

import psycopg
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from week1_async_agent.config import get_settings

logger = logging.getLogger(__name__)


def _default_sql_dir() -> Path:
    cwd_db = Path.cwd() / "db"
    if cwd_db.is_dir():
        return cwd_db
    return Path(__file__).resolve().parents[2] / "db"


def discover_sql_migrations(sql_dir: Path) -> list[Path]:
    """Return all .sql files in sql_dir sorted deterministically by filename."""
    if not sql_dir.is_dir():
        raise FileNotFoundError(f"Migration directory does not exist: {sql_dir}")
    return sorted(p for p in sql_dir.iterdir() if p.is_file() and p.suffix == ".sql")


async def run_migrations(
    database_url: str,
    *,
    sql_dir: Path | None = None,
) -> list[str]:
    """Apply idempotent SQL scripts in order, then run LangGraph checkpointer.setup()."""
    target_dir = sql_dir if sql_dir is not None else _default_sql_dir()
    sql_files = discover_sql_migrations(target_dir)
    applied: list[str] = []

    async with await psycopg.AsyncConnection.connect(database_url, autocommit=True) as conn:
        for sql_file in sql_files:
            sql = sql_file.read_text(encoding="utf-8")
            await conn.execute(sql)
            applied.append(sql_file.name)
            logger.info("Applied SQL migration: %s", sql_file.name)

        checkpointer = AsyncPostgresSaver(cast(Any, conn))
        await checkpointer.setup()
        applied.append("langgraph:checkpointer")
        logger.info("Verified LangGraph checkpointer schema")

    return applied


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    settings = get_settings()
    applied = asyncio.run(run_migrations(settings.database_url))
    logger.info("Migrations complete: %s", ", ".join(applied))


if __name__ == "__main__":
    main()
