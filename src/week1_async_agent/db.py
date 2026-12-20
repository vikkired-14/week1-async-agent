import logging
from typing import Any

import psycopg
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from pgvector.psycopg import register_vector_async
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from week1_async_agent.config import get_settings

logger = logging.getLogger(__name__)

_pool: AsyncConnectionPool[Any] | None = None
_checkpointer: AsyncPostgresSaver | None = None


async def _configure_connection(conn: psycopg.AsyncConnection[Any]) -> None:
    await conn.set_autocommit(True)
    await register_vector_async(conn)


async def init_db_pool() -> AsyncConnectionPool[Any]:
    """Initialize the shared Postgres pool and LangGraph checkpointer tables."""
    global _pool, _checkpointer
    if _pool is not None:
        return _pool

    settings = get_settings()
    pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
        conninfo=settings.database_url,
        min_size=2,
        max_size=10,
        open=False,
        kwargs={"row_factory": dict_row},
        configure=_configure_connection,
    )
    await pool.open(wait=True, timeout=10.0)

    checkpointer = AsyncPostgresSaver(pool)
    await checkpointer.setup()

    _pool = pool
    _checkpointer = checkpointer
    logger.info("PostgreSQL pool and LangGraph checkpointer initialized (min=2, max=10)")
    return _pool


async def close_db_pool() -> None:
    """Gracefully close the shared PostgreSQL pool on app shutdown."""
    global _pool, _checkpointer
    if _pool is not None:
        await _pool.close()
        _pool = None
        _checkpointer = None
        logger.info("PostgreSQL async connection pool closed")


def get_db_pool() -> AsyncConnectionPool[Any] | None:
    """Return the active connection pool, or None if not initialized."""
    return _pool


def get_checkpointer() -> AsyncPostgresSaver | None:
    """Return the active LangGraph Postgres checkpointer, or None in offline tests."""
    return _checkpointer


async def check_db_ready() -> bool:
    """Verify PostgreSQL connectivity for readiness probes."""
    if _pool is None:
        return False
    try:
        async with _pool.connection(timeout=3.0) as conn:
            async with conn.cursor() as cur:
                await cur.execute("SELECT 1")
                return await cur.fetchone() is not None
    except Exception:
        logger.exception("PostgreSQL readiness check failed")
        return False
