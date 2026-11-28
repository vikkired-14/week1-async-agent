# Week 1 — Async AI Transaction Triage Service

An asynchronous AI microservice built with **FastAPI**, **LangChain v1**, **Google Gemini**, **Pydantic v2**, and **LangSmith**. It exposes a typed REST endpoint that investigates simulated ledger transaction failures using tool calling and returns schema-validated JSON triage reports.

---

## 1. What We Built (Day 1 Scope)

1. **Isolated Python 3.12 Environment (`uv`)**: Configured modern Python dependency and virtual environment management using a production-grade `src/` package layout.
2. **LangChain v1 Tool-Calling Agent (`agent.py`)**: Implemented an agent via `create_agent` with a custom ledger lookup tool (`lookup_transaction`) and strict structured output enforcement (`TriageReport`).
3. **Async REST API (`app.py`)**: Wrapped the agent behind an async FastAPI endpoint (`POST /v1/triage`) using `await triage_agent.ainvoke(...)` and Swagger/OpenAPI auto-documentation.
4. **Full Observability (LangSmith)**: Wired environment-driven tracing to inspect multi-step LLM calls, tool invocations, token counts, and per-step latency.

---

## 2. Architecture & Request Lifecycle

When a client sends an incident description to `POST /v1/triage`, the agent runs a two-step ReAct-style tool loop under the hood before returning validated JSON:

```text
Client (Swagger / curl)
   │  POST /v1/triage  {"message": "Transaction TXN-902 failed..."}
   ▼
FastAPI (app.py) — validates TriageRequest (Pydantic v2)
   │  await triage_agent.ainvoke(...)
   ▼
LangChain v1 Agent (agent.py)
   ├──► LLM Call #1 (google_genai:gemini-3.5-flash-lite)
   │       Decides to call tool: lookup_transaction("TXN-902")
   │
   ├──► Tool Execution (lookup_transaction)
   │       Returns: "FAILED | Error: DUPLICATE_IDEMPOTENCY_KEY during reconciliation"
   │
   └──► LLM Call #2 (google_genai:gemini-3.5-flash-lite)
           Synthesizes tool output into strict TriageReport schema
   │
   ▼
FastAPI returns HTTP 200 (validated TriageReport JSON)
   │
   └──► Async telemetry shipped to LangSmith (traces, latency, token usage)
```

---

## 3. Project Structure

```text
week1-async-agent/
├── .env                         # Local API keys & LangSmith config (git-ignored)
├── .gitignore                   # Excludes .env, .venv/, __pycache__/
├── .python-version              # Pins Python 3.12
├── pyproject.toml               # Dependencies and package metadata
├── uv.lock                      # Deterministic lockfile
├── README.md                    # Project documentation
└── src/
    └── week1_async_agent/
        ├── __init__.py          # Marks directory as a Python package
        ├── agent.py             # Pydantic schema, tool definition, LangChain v1 agent
        └── app.py               # FastAPI server & async POST /v1/triage route
```

### Mental Model: Java / Spring Boot to Python AI Stack

| Backend (Java / Spring Boot) | This Project (Python AI Stack) | Role |
| :--- | :--- | :--- |
| `Maven` / `Gradle` + `pom.xml` | `uv` + `pyproject.toml` / `uv.lock` | Dependency & virtualenv management |
| `src/main/java/<pkg>/` | `src/week1_async_agent/` | Isolated package layout (prevents import leaks in tests) |
| Spring Boot Controller | `FastAPI` + `Uvicorn` (ASGI) | Async HTTP server & auto-generated Swagger UI |
| Jackson DTO + Bean Validation | `Pydantic v2 BaseModel` | Strict request/response & LLM JSON schema contracts |
| `CompletableFuture` / WebFlux | `asyncio` (`async def` / `await`) | Non-blocking I/O for LLM API calls |
| APM / Distributed Tracing | `LangSmith` | Trace spans across prompts, tools, tokens, and latency |

---

## 4. Environment & Dependency Setup

### Prerequisites
- **uv** (`0.13.x+`) and **Python 3.12**
- **Google AI Studio API Key** (`GOOGLE_API_KEY`)
- **LangSmith API Key** (`LANGSMITH_API_KEY`)

### Commands Used to Bootstrap
```bash
# 1. Install uv and Python 3.12
curl -LsSf [https://astral.sh/uv/install.sh](https://astral.sh/uv/install.sh) | sh
uv python install 3.12

# 2. Deactivate Conda (if active) to prevent PATH conflicts
conda deactivate

# 3. Initialize project & install dependencies
mkdir week1-async-agent && cd week1-async-agent
uv init --python 3.12
uv add langchain "langchain[google-genai]" fastapi uvicorn pydantic-settings python-dotenv
```

### Environment Variables (`.env`)
Create a `.env` file in the project root (never commit this file):

```env
GOOGLE_API_KEY=your_gemini_api_key_here
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_api_key_here
LANGSMITH_PROJECT=week1-async-agent
```

---

## 5. Code Walkthrough

### `src/week1_async_agent/agent.py`
- **`load_dotenv()`**: Loads API keys and LangSmith tracing flags from `.env` into process environment variables at startup.
- **`TriageReport(BaseModel)`**: Enforces a strict output contract (`transaction_id`, `severity` restricted to `LOW | MEDIUM | HIGH`, `root_cause`, `recommended_action`).
- **`@tool def lookup_transaction(...)`**: Exposes a Python function to the LLM. The docstring and type hints are converted into a JSON tool schema sent to the model so it knows when and how to invoke it.
- **`create_agent(...)`**: LangChain v1's modern agent constructor. Wires together:
  - `model="google_genai:gemini-3.5-flash-lite"` (provider-prefixed string for easy vendor swapping)
  - `tools=[lookup_transaction]`
  - `system_prompt` (instructing the agent to always check the ledger tool before answering)
  - `response_format=TriageReport` (forces structured output validation instead of free-form text)

### `src/week1_async_agent/app.py`
- Imports `TriageReport` and `triage_agent` using package-scoped imports (`from week1_async_agent.agent import ...`).
- Exposes `POST /v1/triage` accepting `TriageRequest` (`{"message": "..."}`) and declaring `response_model=TriageReport`.
- Calls `await triage_agent.ainvoke(...)` asynchronously so Uvicorn's event loop remains free to handle concurrent requests while waiting on LLM network I/O.
- Returns `result["structured_response"]`, which is already parsed into a validated `TriageReport` instance.

---

## 6. Running & Verifying the Service

### Start the Local Server
Because the code uses a `src/` layout, pass `--app-dir src` so Uvicorn resolves the `week1_async_agent` package:

```bash
uv run uvicorn week1_async_agent.app:app --app-dir src --reload
```

Interactive Swagger UI is available at: **`http://127.0.0.1:8000/docs`**

### Verification Tests

**1. Happy Path (Known Failing Transaction — `TXN-902`)**
```bash
curl -s -X POST [http://127.0.0.1:8000/v1/triage](http://127.0.0.1:8000/v1/triage) \
  -H "Content-Type: application/json" \
  -d '{"message": "Transaction TXN-902 failed during daily reconciliation. Please triage it."}' | python3 -m json.tool
```
*Expected:* HTTP `200`, `severity: "HIGH"` or `"MEDIUM"`, `root_cause` citing `DUPLICATE_IDEMPOTENCY_KEY`.

**2. Grounding / Hallucination Check (Missing Transaction — `TXN-999`)**
```bash
curl -s -X POST [http://127.0.0.1:8000/v1/triage](http://127.0.0.1:8000/v1/triage) \
  -H "Content-Type: application/json" \
  -d '{"message": "Check TXN-999, customer says funds did not settle."}' | python3 -m json.tool
```
*Expected:* HTTP `200`, `root_cause` accurately stating `TXN-999` was not found in the ledger rather than fabricating an error.

**3. LangSmith Observability Check**
In `smith.langchain.com` → `week1-async-agent`:
- Confirm 2 LLM spans + 1 `lookup_transaction` tool span per request.
- Review total latency vs. individual LLM round-trip latency.
- Inspect input/output token overhead introduced by tool and structured-output schemas.

---

## 7. Troubleshooting & Setup Log (Issues Resolved)

| Issue Encountered | Root Cause | Resolution |
| :--- | :--- | :--- |
| `mkdir: ~/.config/uv: Permission denied` during `uv` install | `~/.config` was owned by `root` from a prior `sudo` CLI install. | Restored user ownership: `sudo chown -R $(whoami):staff ~/.config`. |
| `(base)` Conda prompt active alongside `.venv` | Conda's base environment auto-activates in shell sessions. | Deactivated Conda (`conda deactivate`) and ran all commands via `uv run ...` to strictly target `.venv`. |
| `ERROR: Could not import module "app"` | Project uses a `src/` layout (`src/week1_async_agent/app.py`), not root-level `app.py`. | Launched Uvicorn with package path and `--app-dir src`: `uv run uvicorn week1_async_agent.app:app --app-dir src --reload`. |
| `ModuleNotFoundError: No module named 'agent'` | `app.py` used a bare sibling import (`from agent import ...`), which fails under `src/` package imports. | Updated import to package-scoped `from week1_async_agent.agent import TriageReport, triage_agent` (or `from .agent import ...`). |
| `ERROR: [Errno 48] Address already in use` | A previous Uvicorn reloader process was still bound to port `8000`. | Freed port with `lsof -ti :8000 \| xargs kill -9` before restarting (or bind another port via `--port 8001`). |

---

## 8. Next Up (Day 2 Roadmap)
- Add **Server-Sent Events (SSE)** streaming (`POST /v1/triage/stream`) using `astream_events`.
- Enforce request timeouts (`asyncio.wait_for`) and handle LLM/API errors gracefully with structured HTTP error responses.
- Add LangChain v1 middleware (`ToolRetryMiddleware`, `ModelFallbackMiddleware`) and provider-agnostic model config via `pydantic-settings`.