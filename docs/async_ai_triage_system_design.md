# System Design: Async AI Transaction Triage Service

This document captures the **High-Level Design (HLD)** and **Low-Level Design (LLD)** for evolving the Week 1 FastAPI + LangChain v1 triage service into a production-ready, fault-tolerant fintech AI microservice.

---

## Part 1: High-Level System Design (HLD)

### 1. Requirements & SLA Targets

| Category | Specification |
| :--- | :--- |
| **Functional** | Accept ledger incident queries (`POST /v1/triage` or SSE stream), inspect transaction/reconciliation state via read-only tools, search operational runbooks (Hybrid RAG), return a strict JSON `TriageReport`, and pause for human approval before any state-mutating action. |
| **Latency** | **p95 TTFT (Time-To-First-Token):** `< 1.2s` (streaming); **p95 end-to-end triage:** `< 4.5s` (2 LLM hops + DB/RAG lookup). |
| **Reliability & Durability** | Graceful failover across LLM providers (Gemini → AWS Bedrock); zero lost state across pod restarts via PostgreSQL checkpointing; idempotent tool retries. |
| **Accuracy & Safety** | Zero fabricated transaction IDs or balances (strict grounding to tool outputs); PII redaction before prompts leave VPC; hard loop cap (`recursion_limit`) to prevent runaway token spend. |
| **Auditability** | Immutable audit record linking `incident_id`, `thread_id`, tool inputs/outputs, model version, token cost, and final `TriageReport`. |

---

### 2. Production System Architecture

```mermaid
flowchart TB
    Client["Clients (On-Call UI / Alert Webhook / PagerDuty / Swagger)"]
    Gateway["API Gateway (Auth, Rate Limit, WAF)"]

    subgraph Service["FastAPI Async Service (Uvicorn + asyncio)"]
        Routes["Routes: /v1/triage | /v1/triage/stream | /v1/triage/{id}/resume"]
        Validation["Pydantic v2 Validation, Timeout Budgets, Correlation IDs"]
        Routes --> Validation
    end

    subgraph Runtime["LangChain v1 / LangGraph Agent Runtime"]
        MW["Middleware Pipeline: PII Redaction | ToolRetry | ModelFallback | HumanInTheLoop"]
        Graph["Compiled StateGraph: Model Node <--> Tool Node"]
        MW --> Graph
    end

    subgraph DataStores["State, Cache & Retrieval"]
        Redis["Redis (Semantic Cache, Token Budgets, Idempotency Locks)"]
        PG["PostgreSQL + pgvector (LangGraph Checkpoints, Hybrid RAG Runbooks, Audit Log)"]
    end

    subgraph LLMs["LLM Providers"]
        PrimaryLLM["Primary: Google Gemini"]
        FallbackLLM["Fallback: AWS Bedrock"]
    end

    subgraph MCP["MCP Tool Layer (Decoupled Adapters)"]
        LedgerTool["Ledger Read Tool (Replica DB / REST)"]
        LogTool["Recon Log Search Tool"]
        RAGTool["Runbook Retriever (Hybrid Search + Reranker)"]
        RemediateTool["Remediation Tool (Gated by Human-in-the-Loop)"]
    end

    Obs["Observability & CI Evals (LangSmith + OpenTelemetry + 50-Case Eval Suite)"]

    Client -->|HTTPS REST / SSE| Gateway
    Gateway --> Routes
    Validation --> MW
    Validation --> Redis
    Graph <--> PG
    Graph --> PrimaryLLM
    Graph -.->|Failover| FallbackLLM
    Graph --> LedgerTool
    Graph --> LogTool
    Graph --> RAGTool
    Graph --> RemediateTool
    Runtime -.->|Async Traces| Obs
```

---

### 3. Core Architectural Decisions & Trade-Offs

| Decision | Choice | Rationale |
| :--- | :--- | :--- |
| **Orchestration** | **LangChain v1 `create_agent` → LangGraph `StateGraph`** | `create_agent` compiles to a LangGraph `StateGraph` under the hood—fast to ship with composable middleware today and seamlessly extensible into multi-node graphs when deterministic routing is needed. |
| **Async Concurrency** | **FastAPI + `asyncio` + `httpx.AsyncClient` / `asyncpg`** | LLM APIs are I/O-bound (1–5s). A non-blocking event loop handles high concurrency without thread-per-request overhead, provided no blocking sync drivers (`requests`, `psycopg2`, `time.sleep`) run inside `async def` handlers. |
| **State Persistence** | **LangGraph `AsyncPostgresSaver` (`thread_id`)** | Keeps FastAPI pods stateless for horizontal scaling while enabling crash recovery, multi-turn follow-ups, and pausing/resuming human approvals across HTTP calls. |
| **Tool Boundary** | **Direct `@tool` (Phase 1) → MCP Server (Phase 2)** | Direct `@tool` keeps Week 1 lean; extracting ledger/log tools behind an **MCP Server** decouples schema ownership and security boundaries so multiple agents reuse the same governed tools. |
| **Structured Output** | **`response_format=TriageReport`** | Guarantees downstream consumers receive strict JSON via provider-native structured output or automatic schema validation retry. |
| **Retrieval Storage** | **PostgreSQL (`pgvector` + `tsvector` RRF) + Reranker** | Avoids adding a separate vector DB tier early on while combining exact error-code lexical search (e.g., `DUPLICATE_IDEMPOTENCY_KEY`) with semantic runbook retrieval. |

---

## Part 2: Low-Level System Design (LLD)

### 1. Target Package & Module Layout

```text
week1-async-agent/
├── pyproject.toml
├── .env
├── docs/
│   └── system-design.md
├── src/week1_async_agent/
│   ├── main.py                    # FastAPI app factory, lifespan (DB/Redis pools), error handlers
│   ├── config.py                  # pydantic-settings (BaseSettings) for env vars, models, timeouts
│   ├── api/
│   │   ├── routes_triage.py       # POST /v1/triage, /v1/triage/stream, /v1/triage/{thread_id}/resume
│   │   └── schemas.py             # Request/Response/Error Pydantic v2 DTOs
│   ├── agent/
│   │   ├── factory.py             # Builds compiled agent (model, tools, middleware, checkpointer)
│   │   ├── prompts.py             # Versioned system prompts with grounding rules
│   │   ├── middleware.py          # Custom hooks (PII redaction, token budget cap, audit logger)
│   │   └── state.py               # Custom AgentState TypedDict (messages + incident metadata)
│   ├── tools/
│   │   ├── ledger_tool.py         # Async @tool lookup_transaction (SQL / HTTP client)
│   │   └── runbook_tool.py        # Async @tool search_runbooks (Hybrid pgvector + BM25)
│   └── repositories/
│       ├── ledger_repo.py         # asyncpg / SQLAlchemy read-only queries
│       └── audit_repo.py          # Writes immutable triage_audit_log rows
└── tests/
    ├── unit/                      # Schema validation, middleware logic, tool error handling
    ├── integration/               # FastAPI TestClient + respx mocked LLM/HTTP calls
    └── evals/                     # 50-case golden dataset + faithfulness/grounding scorer
```

---

### 2. API Contracts & Pydantic v2 Schemas (`api/schemas.py`)

#### Endpoints

| Method & Path | Purpose | Mode | Status Codes |
| :--- | :--- | :--- | :--- |
| `POST /v1/triage` | Synchronous JSON triage for automated webhooks / backend callers | JSON (`ainvoke`) | `200`, `422`, `504` (timeout), `502` (LLM failure) |
| `POST /v1/triage/stream` | Real-time UI streaming of tool progress and final report | SSE (`text/event-stream` via `astream_events`) | `200` (stream), `422` |
| `POST /v1/triage/{thread_id}/resume` | Resume a paused Human-in-the-Loop (`interrupt`) workflow | JSON (`Command(resume=...)`) | `200`, `404`, `409` |
| `GET /health/live` & `/health/ready` | Kubernetes liveness and readiness probes (DB pool & Redis ping) | JSON | `200`, `503` |

#### Core Pydantic Data Contracts

```python
from datetime import datetime
from typing import Literal
from pydantic import BaseModel, Field, field_validator


class TriageRequest(BaseModel):
    incident_id: str | None = Field(default=None, description="Caller idempotency/correlation ID")
    thread_id: str | None = Field(default=None, description="Existing thread for multi-turn follow-up")
    message: str = Field(min_length=5, max_length=4000)


class EvidenceItem(BaseModel):
    source: Literal["LEDGER_DB", "RECON_LOGS", "RUNBOOK_RAG"]
    reference_id: str = Field(description="Transaction ID, log ID, or runbook section")
    excerpt: str = Field(description="Verbatim fact retrieved from tool output")


class TriageReport(BaseModel):
    transaction_id: str = Field(description="Investigated ledger transaction ID")
    severity: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    status: Literal["FOUND", "NOT_FOUND", "INCONCLUSIVE"]
    root_cause: str = Field(description="Concise technical root cause grounded in evidence")
    recommended_action: str
    requires_human_approval: bool = False
    evidence: list[EvidenceItem] = Field(default_factory=list)

    @field_validator("transaction_id")
    @classmethod
    def normalize_txn_id(cls, v: str) -> str:
        return v.strip().upper()


class TriageResponse(BaseModel):
    thread_id: str
    report: TriageReport
    model_used: str
    latency_ms: int
    created_at: datetime
```

#### SSE Event Framing (`POST /v1/triage/stream`)

```text
event: tool_start
data: {"tool": "lookup_transaction", "args": {"transaction_id": "TXN-902"}}

event: tool_end
data: {"tool": "lookup_transaction", "duration_ms": 42}

event: final_report
data: {"thread_id": "thr_8a2f", "report": {"transaction_id": "TXN-902", "severity": "HIGH"}}

event: done
data: {"latency_ms": 1840}
```

---

### 3. Internal Agent Graph & Middleware Execution Flow

```mermaid
flowchart TD
    Start((START)) --> BeforeModel["before_model: PIIMiddleware + ContextBudgetMiddleware"]
    BeforeModel --> ModifyReq["modify_model_request: Versioned Prompt + Tool Schemas + response_format"]
    ModifyReq --> ModelNode["Model Node (Wrapped by ModelFallbackMiddleware)"]
    ModelNode --> AfterModel["after_model: GroundingGuardrail + HumanInTheLoopMiddleware"]
    AfterModel --> HasTools{"Tool calls requested?"}
    HasTools -->|Yes| ToolNode["Tool Node (Wrapped by ToolRetryMiddleware: 3x exp. backoff)"]
    ToolNode -->|Append ToolMessage to AgentState| BeforeModel
    HasTools -->|No| Validate["Validate structured_response against TriageReport"]
    Validate --> End((END))
```

#### Shared Graph State (`agent/state.py`)

```python
from typing import Annotated, TypedDict
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class TriageAgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    incident_id: str
    tool_call_count: int
    structured_response: TriageReport | None
```

---

### 4. End-to-End Request Sequence (`TXN-902`)

```mermaid
sequenceDiagram
    actor Client
    participant API as FastAPI Route
    participant Agent as LangGraph / Middleware
    participant LLM as Gemini API
    participant DB as Postgres (DB + Checkpointer)

    Client->>API: POST /v1/triage {"message": "TXN-902 failed..."}
    API->>API: Validate TriageRequest (Pydantic v2)
    API->>Agent: ainvoke(message, thread_id)
    Agent->>DB: Load checkpoint for thread_id
    DB-->>Agent: Existing state / empty state
    Agent->>Agent: Run PIIMiddleware & ContextBudget
    Agent->>LLM: LLM Call #1 (System Prompt + User Msg + Tool Schemas)
    LLM-->>Agent: tool_call: lookup_transaction("TXN-902")
    Agent->>DB: Save checkpoint
    Agent->>DB: Async SQL SELECT on ledger (with timeout)
    DB-->>Agent: "FAILED | DUPLICATE_IDEMPOTENCY_KEY"
    Agent->>LLM: LLM Call #2 (History + ToolMessage + TriageReport Schema)
    LLM-->>Agent: Validated TriageReport JSON
    Agent->>DB: Save final checkpoint
    Agent-->>API: structured_response (TriageReport)
    API->>DB: Insert immutable triage_audit_log row
    API-->>Client: HTTP 200 JSON (TriageResponse)
```

---

### 5. Database Schema (PostgreSQL + `pgvector`)

1. **LangGraph Checkpointer Tables (auto-managed by `AsyncPostgresSaver.setup()`):**
   * `checkpoints`, `checkpoint_blobs`, `checkpoint_writes` indexed by `(thread_id, checkpoint_ns, checkpoint_id)`.
2. **Operational Runbook Store (Hybrid RAG):**
   ```sql
   CREATE EXTENSION IF NOT EXISTS vector;

   CREATE TABLE runbook_chunks (
       id            UUID PRIMARY KEY,
       doc_id        TEXT NOT NULL,
       section_title TEXT NOT NULL,
       error_codes   TEXT[],
       content       TEXT NOT NULL,
       embedding     VECTOR(1536) NOT NULL,
       tsv           TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
       updated_at    TIMESTAMPTZ DEFAULT NOW()
   );

   CREATE INDEX idx_runbook_hnsw ON runbook_chunks USING hnsw (embedding vector_cosine_ops);
   CREATE INDEX idx_runbook_tsv  ON runbook_chunks USING gin (tsv);
   ```
3. **Immutable Triage Audit Log:**
   ```sql
   CREATE TABLE triage_audit_log (
       id                UUID PRIMARY KEY,
       incident_id       TEXT,
       thread_id         TEXT NOT NULL,
       transaction_id    TEXT,
       severity          TEXT NOT NULL,
       model_used        TEXT NOT NULL,
       prompt_version    TEXT NOT NULL,
       input_tokens      INT NOT NULL,
       output_tokens     INT NOT NULL,
       latency_ms        INT NOT NULL,
       report_json       JSONB NOT NULL,
       langsmith_run_id  TEXT,
       engineer_feedback SMALLINT,
       created_at        TIMESTAMPTZ DEFAULT NOW()
   );
   ```

---

### 6. Failure Modes, Resilience & Guardrails

| Failure Mode | Production Mitigation |
| :--- | :--- |
| **LLM hangs / slow upstream** | Wrap `ainvoke()` in `asyncio.wait_for(..., timeout=25.0)`; map `TimeoutError` to HTTP `504` returning `thread_id` so callers can resume. |
| **Provider outage / HTTP 429** | `ModelFallbackMiddleware` retries transient 429/503 with jitter, then falls back to secondary provider (AWS Bedrock). |
| **Infinite tool-calling loop** | Pass `config={"recursion_limit": 8}`; if exceeded, return `status="INCONCLUSIVE"` and `requires_human_approval=True`. |
| **Hallucinated ledger details** | Require tool verification in system prompt + verbatim `EvidenceItem` citations + CI eval tests with missing IDs (`TXN-999`). |
| **Event-loop blocking** | Strictly use `async def` tools with `asyncpg` / `httpx.AsyncClient` and a single bounded `AsyncConnectionPool` initialized in FastAPI `lifespan`. |
| **Prompt injection in logs** | Delimit retrieved tool data in XML tags (`<ledger_data>...</ledger_data>`) and gate write tools behind `HumanInTheLoopMiddleware`. |

---

### 7. Incremental Build Map

1. **Day 1 (Done):** `FastAPI` + `TriageRequest`/`TriageReport` + `create_agent` + `@tool` + LangSmith.
2. **Days 2–3:** Add `POST /v1/triage/stream` (SSE via `astream_events`), `asyncio.wait_for` timeouts, `config.py` (`pydantic-settings`), `ToolRetryMiddleware`, and `ModelFallbackMiddleware`.
3. **Day 4:** Add `tests/` (`pytest`, `pytest-asyncio`, `respx` HTTP mocks) and `ruff`/`mypy`.
4. **Weeks 3–4:** Add PostgreSQL (`runbook_chunks` with `pgvector` + `tsvector` + reranker) + `triage_audit_log` + 50-case CI eval harness.
5. **Weeks 5–6:** Add `AsyncPostgresSaver` checkpointing, `HumanInTheLoopMiddleware` (`/resume` endpoint), and extract `tools/` into an external MCP server.