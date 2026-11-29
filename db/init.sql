CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS runbook_chunks (
    id            TEXT PRIMARY KEY,
    doc_id        TEXT NOT NULL,
    section_title TEXT NOT NULL,
    error_codes   TEXT[] NOT NULL DEFAULT '{}',
    content       TEXT NOT NULL,
    embedding     VECTOR(768) NOT NULL,
    tsv           TSVECTOR GENERATED ALWAYS AS (
                      to_tsvector('english', section_title || ' ' || content)
                  ) STORED,
    updated_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_runbook_hnsw
    ON runbook_chunks USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_runbook_tsv
    ON runbook_chunks USING gin (tsv);