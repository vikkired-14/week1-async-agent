import asyncio
import re
from dataclasses import dataclass
from pathlib import Path

import psycopg
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pgvector import Vector
from pgvector.psycopg import register_vector_async

from week1_async_agent.config import get_settings

RUNBOOKS_DIR = Path("data/runbooks")
ERROR_CODE_PATTERN = re.compile(r"\b[A-Z][A-Z0-9_]{3,}\b")


@dataclass(frozen=True)
class RunbookChunk:
    chunk_id: str
    doc_id: str
    section_title: str
    error_codes: list[str]
    content: str


def parse_markdown_runbooks(directory: Path) -> list[RunbookChunk]:
    """Split markdown runbooks by '## ' section headers and extract error codes."""
    chunks: list[RunbookChunk] = []
    for path in directory.glob("*.md"):
        raw_text = path.read_text(encoding="utf-8")
        sections = [s.strip() for s in re.split(r"(?m)^## ", raw_text) if s.strip()]

        for i, section in enumerate(sections, start=1):
            lines = section.splitlines()
            title = lines[0].strip()
            body = "\n".join(lines[1:]).strip()
            codes = sorted(set(ERROR_CODE_PATTERN.findall(body)))

            chunks.append(
                RunbookChunk(
                    chunk_id=f"{path.stem}::section_{i}",
                    doc_id=path.name,
                    section_title=title,
                    error_codes=codes,
                    content=body,
                )
            )
    return chunks


async def ingest_runbooks() -> int:
    settings = get_settings()
    chunks = parse_markdown_runbooks(RUNBOOKS_DIR)
    if not chunks:
        raise ValueError(f"No markdown runbooks found in {RUNBOOKS_DIR}")
    embedder = GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model,
        task_type="RETRIEVAL_DOCUMENT",
        output_dimensionality=settings.embedding_dimensions,
    )
    texts = [f"{c.section_title}\n\n{c.content}" for c in chunks]
    vectors = await embedder.aembed_documents(texts)

    upsert_sql = """
                    INSERT INTO runbook_chunks (
                        id, doc_id, section_title, error_codes, content, embedding
                    )
                    VALUES (
                        %(id)s, %(doc_id)s, %(section_title)s,
                        %(error_codes)s, %(content)s, %(embedding)s
                    )
                    ON CONFLICT (id) DO UPDATE SET
                        section_title = EXCLUDED.section_title,
                        error_codes   = EXCLUDED.error_codes,
                        content       = EXCLUDED.content,
                        embedding     = EXCLUDED.embedding,
                        updated_at    = NOW();
               """

    async with await psycopg.AsyncConnection.connect(settings.database_url) as conn:
        await register_vector_async(conn)
        async with conn.cursor() as cur:
            for chunk, vector in zip(chunks, vectors, strict=True):
                await cur.execute(
                    upsert_sql,
                    {
                        "id": chunk.chunk_id,
                        "doc_id": chunk.doc_id,
                        "section_title": chunk.section_title,
                        "error_codes": chunk.error_codes,
                        "content": chunk.content,
                        "embedding": Vector(vector),
                    },
                )
        await conn.commit()

    return len(chunks)


if __name__ == "__main__":
    count = asyncio.run(ingest_runbooks())
    print(f"Ingested {count} runbook chunks into PostgreSQL.")
