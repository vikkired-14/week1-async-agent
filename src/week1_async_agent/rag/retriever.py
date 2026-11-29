import asyncio
import sys
from typing import Any

import psycopg
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pgvector import Vector
from pgvector.psycopg import register_vector_async
from psycopg.rows import dict_row

from week1_async_agent.config import get_settings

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


async def hybrid_search_runbooks(
    query: str,
    *,
    top_k: int = 3,
    candidate_limit: int = 20,
    rrf_k: int = 60,
) -> list[dict[str, Any]]:
    """Run pgvector semantic search + Postgres FTS and fuse rankings with RRF."""
    settings = get_settings()
    embedder = GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model,
        task_type="RETRIEVAL_QUERY",
        output_dimensionality=settings.embedding_dimensions,
    )
    query_vector = await embedder.aembed_query(query)

    async with await psycopg.AsyncConnection.connect(
        settings.database_url,
        row_factory=dict_row,
    ) as conn:
        await register_vector_async(conn)
        async with conn.cursor() as cur:
            await cur.execute(
                HYBRID_RRF_SQL,
                {
                    "embedding": Vector(query_vector),
                    "query": query,
                    "candidate_limit": candidate_limit,
                    "rrf_k": rrf_k,
                    "top_k": top_k,
                },
            )
            return list(await cur.fetchall())


if __name__ == "__main__":
    user_query = " ".join(sys.argv[1:]) or "DUPLICATE_IDEMPOTENCY_KEY"
    results = asyncio.run(hybrid_search_runbooks(user_query, top_k=3))
    for row in results:
        print(
            f"[{row['rrf_score']}] (sem={row['semantic_rank']}, kw={row['keyword_rank']}) "
            f"{row['section_title']} ({row['doc_id']})"
        )
