# ADR-001: Hybrid RAG in PostgreSQL with Reciprocal Rank Fusion

* **Status:** Accepted
* **Date:** 2026-12-25

## Context

Payment triage queries combine natural-language symptoms ("customer charged twice during settlement") with exact machine identifiers (`DUPLICATE_IDEMPOTENCY_KEY`, `GATEWAY_SETTLEMENT_TIMEOUT`, reason codes). Semantic-only vector search misses exact error strings, while keyword-only search misses paraphrased incident descriptions. The system already runs PostgreSQL 17 for LangGraph checkpoints, audit logs, and approval SLA state.

## Decision

Store runbook chunks and embeddings in PostgreSQL 17 using `pgvector` alongside native `tsvector` full-text search (FTS), and fuse the top vector and lexical candidates in SQL using Reciprocal Rank Fusion (`k=60`) rather than introducing a standalone vector database (e.g., Pinecone, Qdrant, or Weaviate).

## Consequences & Trade-offs

* **Pros:**
  * Handles both semantic intent and exact fintech error codes in one query (`Recall@3 = 1.0000`).
  * Eliminates an extra distributed datastore, cross-service sync pipeline, and failure domain.
  * Supports transactional consistency and metadata filtering (`WHERE service = ...`) alongside existing relational tables.
* **Cons & Scaling Path:**
  * Vector indexing shares CPU and RAM with transactional checkpoint writes.
  * At tens of millions of chunks or high-QPS search workloads, runbook retrieval should move to a dedicated read replica or standalone vector search engine while keeping the `hybrid_search_runbooks()` interface unchanged.
