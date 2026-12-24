import asyncio
import logging
import sys
import time
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any

import psycopg
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pgvector import Vector
from pgvector.psycopg import register_vector_async
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from week1_async_agent.config import get_settings

logger = logging.getLogger(__name__)

HYBRID_RRF_SQL = """
WITH semantic AS (
    SELECT
        id,
        ROW_NUMBER() OVER (ORDER BY embedding <=> %(embedding)s) AS rank_ix
    FROM runbook_chunks
    ORDER BY embedding <=> %(embedding)s
    LIMIT %(candidate_limit)s
),
keyword AS (
    SELECT
        id,
        ROW_NUMBER() OVER (
            ORDER BY ts_rank_cd(tsv, websearch_to_tsquery('english', %(query)s)) DESC
        ) AS rank_ix
    FROM runbook_chunks
    WHERE tsv @@ websearch_to_tsquery('english', %(query)s)
    ORDER BY ts_rank_cd(tsv, websearch_to_tsquery('english', %(query)s)) DESC
    LIMIT %(candidate_limit)s
),
fused AS (
    SELECT
        COALESCE(s.id, k.id) AS id,
        COALESCE(1.0 / (%(rrf_k)s + s.rank_ix), 0.0)
            + COALESCE(1.0 / (%(rrf_k)s + k.rank_ix), 0.0) AS rrf_score,
        s.rank_ix AS semantic_rank,
        k.rank_ix AS keyword_rank
    FROM semantic s
    FULL OUTER JOIN keyword k ON s.id = k.id
)
SELECT
    r.id,
    r.doc_id,
    r.section_title,
    r.error_codes,
    r.content,
    f.semantic_rank,
    f.keyword_rank,
    ROUND(f.rrf_score::numeric, 5) AS rrf_score
FROM fused f
JOIN runbook_chunks r ON r.id = f.id
ORDER BY f.rrf_score DESC
LIMIT %(top_k)s;
"""


@lru_cache
def _get_query_embedder() -> GoogleGenerativeAIEmbeddings:
    settings = get_settings()
    return GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model,
        task_type="RETRIEVAL_QUERY",
        output_dimensionality=settings.embedding_dimensions,
    )


async def _execute_hybrid_rrf_query(
    conn: psycopg.AsyncConnection[Any], params: dict[str, Any]
) -> list[dict[str, Any]]:
    """Execute the hybrid RRF SQL query with the given parameters."""
    async with conn.cursor(row_factory=dict_row) as cur:
        await cur.execute(HYBRID_RRF_SQL, params)
        return list(await cur.fetchall())


def cap_chunks_per_doc[T](
    items: Sequence[T],
    top_k: int,
    get_doc_id: Callable[[T], str],
    *,
    max_per_doc: int = 2,
) -> list[T]:
    if top_k <= 0:
        return []
    if max_per_doc <= 0:
        raise ValueError("max_per_doc must be >= 1")

    selected: list[T] = []
    overflow: list[T] = []
    counts: dict[str, int] = {}
    for item in items:
        doc_id = get_doc_id(item)
        current_count = counts.get(doc_id, 0)
        if current_count < max_per_doc:
            selected.append(item)
            counts[doc_id] = current_count + 1
            if len(selected) == top_k:
                return selected
        else:
            overflow.append(item)
    for item in overflow:
        if len(selected) == top_k:
            break
        selected.append(item)
    return selected


async def hybrid_search_runbooks(
    query: str,
    *,
    top_k: int = 3,
    candidate_limit: int = 20,
    rrf_k: int = 60,
    pool: AsyncConnectionPool | None = None,
) -> list[dict[str, Any]]:
    """Run pgvector semantic search + Postgres FTS and fuse rankings with RRF."""
    embed_started = time.perf_counter()
    query_vector = await _get_query_embedder().aembed_query(query)
    embed_ms = (time.perf_counter() - embed_started) * 1000

    params: dict[str, Any] = {
        "embedding": Vector(query_vector),
        "query": query,
        "candidate_limit": candidate_limit,
        "rrf_k": rrf_k,
        "top_k": max(top_k, candidate_limit),
    }
    db_started = time.perf_counter()
    if pool is not None:
        async with pool.connection(timeout=10.0) as conn:
            candidates = await _execute_hybrid_rrf_query(conn, params)
    else:
        settings = get_settings()
        async with await psycopg.AsyncConnection.connect(settings.database_url) as conn:
            await register_vector_async(conn)
            candidates = await _execute_hybrid_rrf_query(conn, params)
    db_ms = (time.perf_counter() - db_started) * 1000

    results = cap_chunks_per_doc(
        candidates,
        top_k,
        get_doc_id=lambda row: str(row["doc_id"]),
        max_per_doc=2,
    )
    logger.info(
        "Hybrid search latency | embed_ms=%.1f db_ms=%.1f candidates=%d returned=%d",
        embed_ms,
        db_ms,
        len(candidates),
        len(results),
    )
    return results


if __name__ == "__main__":
    user_query = " ".join(sys.argv[1:]) or "DUPLICATE_IDEMPOTENCY_KEY"
    results = asyncio.run(hybrid_search_runbooks(user_query, top_k=3))
    for row in results:
        print(
            f"[{row['rrf_score']}] (sem={row['semantic_rank']}, kw={row['keyword_rank']}) "
            f"{row['section_title']} ({row['doc_id']})"
        )
