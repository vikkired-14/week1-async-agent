import logging

from pgvector.psycopg import register_vector_async
from psycopg_pool import AsyncConnectionPool

from week1_async_agent.config import get_settings

logger = logging.getLogger(__name__)
_pool: AsyncConnectionPool | None = None


async def init_db_pool() -> AsyncConnectionPool:
    """Initialize the async connection pool to the Postgres database."""
    global _pool
    if _pool is None:
        settings = get_settings()
        pool = AsyncConnectionPool(
            conninfo=settings.database_url,
            min_size=2,
            max_size=10,
            open=False,
            configure=register_vector_async,
        )
        await pool.open(wait=True, timeout=10.0)
        _pool = pool
        logger.info("PostgreSQL async connection pool opened (min=2, max=10)")
        return _pool


async def close_db_pool() -> None:
    """Close the async connection pool to the Postgres database."""
    global _pool
    if _pool is not None:
        await _pool.close()
        logger.info("PostgreSQL async connection pool closed")
        _pool = None


async def get_db_pool() -> AsyncConnectionPool:
    """Get the async connection pool to the Postgres database, initializing it if necessary."""
    global _pool
    if _pool is None:
        await init_db_pool()
    return _pool


async def check_db_ready() -> bool:
    """Check if the database is ready to accept connections."""
    if _pool is None:
        return False
    try:
        async with _pool.connection(timeout=10.0) as conn:
            async with conn.cursor() as cur:
                await cur.execute("SELECT 1;")
                result = await cur.fetchone()
                return result is not None and result[0] == 1
    except Exception as e:
        logger.exception("Database readiness check failed: %s", e)
        return False
