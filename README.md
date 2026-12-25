# Async Fintech Payment Triage Agent

Production-hardened, asynchronous AI incident-triage service built with **FastAPI**, **LangGraph**, **PostgreSQL 17 (`pgvector` + FTS)**, **Gemini**, and **Model Context Protocol (MCP)**. Designed for high-risk payment operations where deterministic policy enforcement, fail-closed human-in-the-loop (HITL) approvals, and concurrency safety cannot be left to prompt instructions alone.

## System Architecture

```mermaid
flowchart LR
    Client[Client / SSE / SLA Cron] --> MW[Pure ASGI Middleware: RequestID + MaxBodySize]
    MW --> API[FastAPI Async API]
    API --> Lock[Postgres Advisory Lock]
    API --> Graph[Parent LangGraph + AsyncPostgresSaver]

    subgraph Subgraphs
        Graph --> Inv[Investigation Subgraph: LLM + Tools]
        Inv --> Rem[Remediation Subgraph: Deterministic Policy + Alert + HITL]
    end

    Inv --> RAG[Hybrid RAG: pgvector + Postgres FTS + RRF]
    Inv --> Ledger[Transaction Ledger Tool]
    MCP[MCP Server: stdio / streamable-http] --> RAG
    MCP --> Ledger

    RAG --> PG[(PostgreSQL 17 + pgvector)]
    Graph --> PG
    Lock --> PG
```

## Measured Benchmarks

All metrics below were collected against live Gemini + PostgreSQL 17 (`pgvector`) runs and the containerized Docker API (single Uvicorn worker, `AsyncConnectionPool(max_size=20)`).

| Category | Metric | Measured Result | Notes |
| :--- | :--- | :--- | :--- |
| **Hybrid Retrieval** | `Recall@3` / `MRR@3` | `1.0000` / `TBD` | `pgvector` cosine + Postgres FTS fused via RRF (`k=60`) |
| **Generation & Grounding** | Citation Precision / Recall | `1.0000` / `1.0000` | Live eval (`6` cases: `4` in-scope, `2` out-of-scope) |
| **Generation & Grounding** | Groundedness / Abstention | `1.0000` / `1.0000` | LLM-as-judge groundedness + strict OOS abstention gate |
| **Policy Governance** | Deterministic Policy Accuracy | `100%` | Enforced in Python over non-runbook `ToolMessage` evidence |
| **End-to-End Latency** | Avg Live Triage Latency | `11,294.9 ms` | Full investigate -> synthesize -> policy graph run |
| **DB Pool Saturation** | `/ready` (`n=200, conc=50`) | `268.3 rps` (`p50=117.5ms`, `p95=448.5ms`) | `0` errors at 2.5x pool size (`max_size=20`) |
| **Concurrency Safety** | Same-Thread Lock Contention (`conc=10`) | `1 x 200 OK`, `9 x 409 Conflict` | `0` errors; losing callers rejected in `p50=86.2ms` |
| **Event-Loop Health** | `/health` During Active LLM (`conc=10`) | `201.2 rps` (`p50=40.2ms`, `p95=81.5ms`) | `0` errors while a `3.8s` Gemini triage ran concurrently |

## Key Engineering Highlights

* **Composable Subgraph Architecture (`subgraphs.py`):** Isolates probabilistic LLM investigation (`investigate` -> `tools` -> `synthesize`) from 100% deterministic governance (`policy_check` -> `notify_oncall` -> `human_approval`), with parent-only checkpointer ownership for unified HITL `interrupt()` resume.
* **Hybrid RAG in Postgres (`rag/retriever.py`):** Combines semantic vector search (`pgvector`) with exact keyword matching (`tsvector` FTS) via Reciprocal Rank Fusion (`k=60`) so exact payment error codes (`DUPLICATE_IDEMPOTENCY_KEY`) rank accurately without a separate vector database.
* **Race-Safe HITL & Fail-Closed SLA Sweeper (`app.py`, `db/03-pending-approvals.sql`):** Protects concurrent `/v1/triage`, `/approve`, and `/v1/internal/sla/sweep` calls with `pg_try_advisory_lock` plus in-lock `aget_state()` re-verification; expired approvals fail closed (`REJECTED`).
* **Prompt-Injection & Endpoint Hardening (`security.py`):** Wraps external incident text in escaped `untrusted_data` tags, redacts PII, enforces `X-Internal-API-Key` on internal/debug routes, and rejects oversized payloads (`413`) via pure ASGI middleware that preserves SSE streaming.
* **Decoupled MCP Tool Server (`mcp_server.py`):** Exposes `lookup_transaction`, `search_runbooks`, and `triage://policy/high-risk-codes` over both `stdio` and `streamable-http` transports.
* **Structured Observability (`observability.py`):** Pure ASGI `RequestIdMiddleware` with `ContextVar` propagation (`req=` / `thread=`), per-node `timed_node()` instrumentation, and split `embed_ms` / `db_ms` RAG telemetry.
* **Production Packaging & CI (`Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml`):** Multi-stage non-root `uv` image, one-shot pre-boot `migrate` container (`run_db_migrations_on_startup=False`), health/readiness probes, and GitHub Actions running `ruff`, `mypy`, offline `pytest`, and Docker build checks.

## Quickstart

### 1. Run the Full Stack with Docker Compose

```bash
cp .env.example .env
# Add your Gemini API key to .env

docker compose up -d --build
docker compose ps -a
```

Verify readiness and run a triage request:

```bash
curl -i [http://127.0.0.1:8000/ready](http://127.0.0.1:8000/ready)

curl -s -X POST [http://127.0.0.1:8000/v1/triage](http://127.0.0.1:8000/v1/triage) \
  -H "Content-Type: application/json" \
  -H "X-Request-ID: quickstart-1" \
  -d '{"message": "Investigate TXN-901"}'
```

### 2. Run Verification, Load Tests & MCP Server Locally

```bash
# Offline quality gates (format, lint, strict types, unit tests)
uv run ruff format --check src tests
uv run ruff check src tests
uv run mypy src tests
uv run pytest -v

# Concurrency & advisory-lock load test against running Docker API
uv run python -m week1_async_agent.load_test

# Standalone MCP server (Streamable HTTP on port 8001)
uv run python -m week1_async_agent.mcp_server --transport streamable-http --port 8001
```

## Architecture Decision Records

* [ADR-001: Hybrid RAG in PostgreSQL with Reciprocal Rank Fusion](docs/adr/001-hybrid-rag-postgres-rrf.md)
* [ADR-002: Deterministic Governance and Investigation vs. Remediation Subgraphs](docs/adr/002-deterministic-governance-and-subgraphs.md)
* [ADR-003: Advisory Thread Locks and Decoupled Pre-Boot Migrations](docs/adr/003-advisory-locks-and-decoupled-migrations.md)
