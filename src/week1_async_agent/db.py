import hashlib
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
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
_local_active_threads: set[str] = set()


class ThreadLockConflictError(Exception):
    """Raised when another request is already actively mutating the same thread_id."""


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


def _thread_lock_key(thread_id: str) -> int:
    """Deterministically hash a thread_id into a signed 64-bit Postgres BIGINT key."""
    digest = hashlib.sha256(thread_id.encode("utf-8")).digest()[:8]
    return int.from_bytes(digest, byteorder="big", signed=True)


@asynccontextmanager
async def acquire_thread_lock(thread_id: str) -> AsyncIterator[None]:
    """Acquire a non-blocking per-thread lock (Postgres advisory lock, or local set offline)."""
    pool = _pool
    if pool is None:
        # Offline tests: use a local in-memory set to simulate advisory locks
        if thread_id in _local_active_threads:
            raise ThreadLockConflictError(f"Thread {thread_id} is already locked")
        _local_active_threads.add(thread_id)
        try:
            yield
        finally:
            _local_active_threads.discard(thread_id)
        return
    lock_key = _thread_lock_key(thread_id)
    async with pool.connection() as conn:
        async with conn.cursor() as curr:
            await curr.execute("SELECT pg_try_advisory_lock(%s) AS acquired", (lock_key,))
            row = await curr.fetchone()
            acquired = bool(row["acquired"]) if row else False
            if not acquired:
                raise ThreadLockConflictError(
                    f"Triage thread '{thread_id}' is already being processed."
                )
            try:
                yield
            finally:
                await conn.execute("SELECT pg_advisory_unlock(%s)", (lock_key,))
