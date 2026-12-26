import hashlib
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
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
        min_size=settings.db_pool_min_size,
        max_size=settings.db_pool_max_size,
        open=False,
        kwargs={"row_factory": dict_row},
        configure=_configure_connection,
    )
    await pool.open(wait=True, timeout=settings.db_pool_timeout_seconds)

    checkpointer = AsyncPostgresSaver(pool)
    if settings.run_db_migrations_on_startup:
        await checkpointer.setup()

    _pool = pool
    _checkpointer = checkpointer
    logger.info(
        "PostgreSQL pool and LangGraph checkpointer initialized "
        "(min=%d, max=%d, startup_migrations=%s)",
        settings.db_pool_min_size,
        settings.db_pool_max_size,
        settings.run_db_migrations_on_startup,
    )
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


@dataclass
class PruneResult:
    """Summary of a checkpoint retention sweep."""

    scanned: int = 0
    pruned_thread_ids: list[str] = field(default_factory=list)
    dry_run_thread_ids: list[str] = field(default_factory=list)
    skipped_pending: int = 0
    skipped_locked: int = 0


def _has_pending_interrupt(snapshot: Any) -> bool:
    """Check if a LangGraph StateSnapshot has any pending interrupts."""
    for task in getattr(snapshot, "tasks", None) or ():
        if getattr(task, "interrupts", None):
            return True
    return False


async def list_expired_checkpoint_threads(
    older_than: datetime,
    *,
    limit: int = 100,
    thread_id_prefix: str | None = None,
) -> list[str]:
    """List thread_ids of checkpoints older than the given datetime."""
    pool = _pool
    if pool is None:
        logger.warning("Postgres pool not initialized; cannot list expired checkpoints")
        return []
    if thread_id_prefix is not None:
        query = """
            SELECT thread_id
            FROM checkpoints
            WHERE checkpoint ? 'ts' AND thread_id LIKE %s
            GROUP BY thread_id
            HAVING MAX((checkpoint->>'ts')::timestamptz) < %s
            ORDER BY MAX((checkpoint->>'ts')::timestamptz) ASC
            LIMIT %s
        """
        params: tuple[Any, ...] = (f"{thread_id_prefix}%", older_than, limit)
    else:
        query = """
        SELECT thread_id
        FROM checkpoints
        WHERE checkpoint ? 'ts'
        GROUP BY thread_id
        HAVING MAX((checkpoint->>'ts')::timestamptz) < %s
        ORDER BY MAX((checkpoint->>'ts')::timestamptz) ASC
        LIMIT %s
       """
        params = (older_than, limit)
    async with pool.connection() as conn:
        async with conn.cursor() as curr:
            await curr.execute(query, params)
            rows = await curr.fetchall()

    return [str(row["thread_id"]) for row in rows]


async def prune_expired_threads(
    agent: Any,
    checkpointer: Any,
    *,
    older_than: datetime | None = None,
    retention_days: int = 30,
    limit: int = 100,
    dry_run: bool = False,
    thread_id_prefix: str | None = None,
    candidate_thread_ids: list[str] | None = None,
) -> PruneResult:
    """Safely prune completed threads older than cutoff while protecting active HITL threads."""
    cutoff = older_than or (datetime.now(UTC) - timedelta(days=retention_days))
    candidates = (
        candidate_thread_ids
        if candidate_thread_ids is not None
        else await list_expired_checkpoint_threads(
            older_than=cutoff,
            limit=limit,
            thread_id_prefix=thread_id_prefix,
        )
    )
    result = PruneResult(scanned=len(candidates))

    for thread_id in candidates:
        try:
            async with acquire_thread_lock(thread_id):
                snapshot = await agent.aget_state({"configurable": {"thread_id": thread_id}})
                if _has_pending_interrupt(snapshot) or bool(getattr(snapshot, "next", ())):
                    result.skipped_pending += 1
                    continue
                if dry_run:
                    result.dry_run_thread_ids.append(thread_id)
                else:
                    await checkpointer.adelete_thread(thread_id)
                    result.pruned_thread_ids.append(thread_id)
        except ThreadLockConflictError:
            result.skipped_locked += 1
            continue

    return result


async def upsert_pending_approval(
    *,
    thread_id: str,
    transaction_id: str,
    severity: str,
) -> None:
    """Record (or reset on a new turn) a thread paused at PENDING_APPROVAL."""
    if _pool is None:
        return
    async with _pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO pending_approvals (thread_id, transaction_id, severity)
                VALUES (%s, %s, %s)
                ON CONFLICT (thread_id) DO UPDATE SET
                    transaction_id = EXCLUDED.transaction_id,
                    severity = EXCLUDED.severity,
                    created_at = NOW(),
                    escalated_at = NULL,
                    resolved_at = NULL,
                    resolution = NULL
                """,
                (thread_id, transaction_id, severity),
            )


async def list_open_pending_approvals(*, limit: int = 100) -> list[dict[str, Any]]:
    """Return open (unresolved) pending approvals oldest-first."""
    if _pool is None:
        return []
    async with _pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT
                    thread_id,
                    transaction_id,
                    severity,
                    created_at,
                    (escalated_at IS NOT NULL) AS escalated
                FROM pending_approvals
                WHERE resolved_at IS NULL
                ORDER BY created_at ASC
                LIMIT %s
                """,
                (limit,),
            )
            return list(await cur.fetchall())


async def mark_approval_escalated(thread_id: str) -> None:
    """Stamp escalated_at once so repeat sweeps do not re-page secondary on-call."""
    if _pool is None:
        return
    async with _pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                UPDATE pending_approvals
                SET escalated_at = NOW()
                WHERE thread_id = %s AND resolved_at IS NULL AND escalated_at IS NULL
                """,
                (thread_id,),
            )


async def mark_approval_resolved(thread_id: str, resolution: str) -> None:
    """Close a pending approval after human sign-off or SLA expiry."""
    if _pool is None:
        return
    async with _pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                UPDATE pending_approvals
                SET resolved_at = NOW(), resolution = %s
                WHERE thread_id = %s AND resolved_at IS NULL
                """,
                (resolution, thread_id),
            )
