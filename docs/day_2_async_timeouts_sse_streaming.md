# Day 2 — `asyncio`, Timeouts, Error Handling & SSE Streaming

This document covers everything built and learned on **Day 2** of the `week1-async-agent` service: hardening the synchronous-feeling `POST /v1/triage` endpoint with production latency/error guardrails and adding real-time **Server-Sent Events (SSE)** streaming via `POST /v1/triage/stream`.

---

## 1. What We Built (Day 2 Scope)

1. **Non-Blocking Async Tool (`agent.py`)**: Converted `lookup_transaction` to `async def` using `await asyncio.sleep(0.3)` to model real non-blocking database/API I/O.
2. **Hard Latency & Loop Budgets (`app.py`)**: Added `asyncio.wait_for` (`25s`), `asyncio.timeout` (`30s`), and LangGraph `recursion_limit=8` to prevent hanging requests and runaway token loops.
3. **Structured HTTP Error Mapping (`POST /v1/triage`)**: Mapped `TimeoutError` to HTTP `504 Gateway Timeout` and upstream LLM/provider failures to HTTP `502 Bad Gateway`.
4. **Real-Time SSE Streaming (`POST /v1/triage/stream`)**: Streamed live agent lifecycle events (`tool_start`, `tool_end`, `token`, `final_report`, `done`, `error`) over HTTP using LangChain's `astream_events(version="v2")` and FastAPI's `StreamingResponse`.

---

## 2. Core Concept: Python `asyncio` vs. Java / Spring Boot

In Spring Boot (Tomcat), each incoming HTTP request is assigned its own OS thread—blocking on a DB query only blocks that single thread. In FastAPI (`uvicorn`), **one single-threaded event loop handles all concurrent requests**.

* **Never call inside `async def`:** `time.sleep()`, `requests.get()`, or synchronous DB drivers (`psycopg2`). They freeze the entire server for every user until they finish.
* **Always call inside `async def`:** `await asyncio.sleep()`, `httpx.AsyncClient`, and `asyncpg`. `await` yields control back to the event loop while waiting on network I/O.

### Mental Model: Spring Boot / Java to Python Streaming

| Java / Spring Concept | Python / FastAPI Equivalent |
| :--- | :--- |
| `Flux<ServerSentEvent<T>>` / `SseEmitter` | `StreamingResponse(event_generator(), media_type="text/event-stream")` |
| `StreamingResponseBody` lambda capturing `payload` | Nested `async def event_generator()` closure inside route handler |
| Reactive `sink.next(...)` | `yield format_sse(...)` |
| `Flux.timeout(Duration.ofSeconds(30))` | `async with asyncio.timeout(30.0):` |
| `System.nanoTime()` | `time.perf_counter()` |
| Jackson `objectMapper.writeValueAsString(dto)` | `json.dumps(report.model_dump())` |
| `doOnCancel(...)` | `except asyncio.CancelledError: ... raise` |

---

## 3. Detailed Code Walkthrough

### A. Async Tool Definition (`src/week1_async_agent/agent.py`)

```python
@tool
async def lookup_transaction(transaction_id: str) -> str:
    """Look up status and error logs for a ledger transaction ID (e.g., TXN-902)."""
    # Simulates non-blocking DB/API I/O (never use time.sleep in async code)
    await asyncio.sleep(0.3)

    mock_ledger = {
        "TXN-901": "SETTLED | Amount: 4500.00 | No errors",
        "TXN-902": "FAILED | Error: DUPLICATE_IDEMPOTENCY_KEY during reconciliation",
    }
    return mock_ledger.get(transaction_id.strip().upper(), f"Transaction {transaction_id} not found.")
```

* **`async def`**: Tells LangGraph's tool node to `await` this tool on the event loop instead of running it synchronously.
* **`.strip().upper()`**: Normalizes minor LLM formatting variations (e.g., `" txn-902 "`) before lookup.

---

### B. Hardened REST Endpoint (`POST /v1/triage` in `app.py`)

```python
@app.post("/v1/triage", response_model=TriageReport)
async def triage_incident(payload: TriageRequest) -> TriageReport:
    try:
        result = await asyncio.wait_for(
            triage_agent.ainvoke(
                {"messages": [{"role": "user", "content": payload.message}]},
                config={"recursion_limit": AGENT_RECURSION_LIMIT},
            ),
            timeout=AGENT_TIMEOUT_SECONDS,
        )
    except TimeoutError as exc:
        logger.warning("Triage request timed out after %.1fs", AGENT_TIMEOUT_SECONDS)
        raise HTTPException(
            status_code=504,
            detail=f"Triage agent timed out after {AGENT_TIMEOUT_SECONDS}s.",
        ) from exc
    except Exception as exc:
        logger.exception("Upstream triage agent failure")
        raise HTTPException(
            status_code=502,
            detail="Upstream AI triage service failed. Please retry.",
        ) from exc

    return result["structured_response"]
```

* **`asyncio.wait_for(..., timeout=25.0)`**: Enforces a hard wall-clock deadline on the entire multi-step `ainvoke()` call.
* **`config={"recursion_limit": 8}`**: Caps the maximum number of LangGraph state transitions so a confused LLM cannot loop infinitely and burn tokens.
* **`504` vs `502`**: Distinguishes latency budget breaches (`504 Gateway Timeout`) from upstream model/API failures (`502 Bad Gateway`), keeping internal stack traces in server logs (`logger.exception`) rather than leaking them to clients.

---

### C. SSE Streaming Endpoint (`POST /v1/triage/stream` in `app.py`)

#### 1. Why We Use `def` Inside `def` (Nested Async Generator / Closure)
* Putting `yield` directly inside `triage_incident_stream` would turn the route itself into a generator instead of returning a `StreamingResponse` with custom SSE headers.
* Nesting `async def event_generator()` creates a **closure** that automatically captures `payload.message` from the outer route function.
* When `triage_incident_stream` returns `StreamingResponse(event_generator(), ...)`, FastAPI immediately sends HTTP `200 OK` headers and then pulls chunks lazily from `event_generator()` on every `yield`.

#### 2. SSE Wire Format (`format_sse`)
```python
def format_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"
```
According to the W3C SSE spec, each frame consists of an `event:` line, a `data:` JSON line, and a trailing **double newline (`\n\n`)** that tells the client to dispatch the event immediately.

#### 3. LangChain Event Filtering (`astream_events(version="v2")`)

| Event Kind (`event["event"]`) | When It Fires | What We Emit & Why |
| :--- | :--- | :--- |
| **`on_tool_start`** | Right before `lookup_transaction` executes | `event: tool_start` with tool name and arguments so UIs can show live progress. |
| **`on_tool_end`** | Right after `lookup_transaction` returns | `event: tool_end`. Extracts `raw_output.content` because LangChain wraps tool results in a `ToolMessage` object that `json.dumps()` cannot serialize directly. |
| **`on_chat_model_stream`** | As the LLM streams text chunks | `event: token` when `chunk.content` is a non-empty string. *(With strict `response_format=TriageReport`, models often emit structured tool-call chunks instead of plain text, so zero `token` events is normal.)* |
| **`on_chain_end`** | When an outer graph/chain finishes | `event: final_report` using `report.model_dump()`. Guarded by `report_sent = False` so nested LangGraph layers do not emit duplicate final reports. |

#### 4. In-Band Error Handling & Proxy Headers
Once HTTP `200 OK` headers are flushed for an SSE stream, you can no longer change the HTTP status code to `504` or `502`. Errors must be sent **in-band** as `event: error` frames:
* **`async with asyncio.timeout(30.0):`**: Enforces one shared deadline across the entire `async for` stream loop.
* **`except TimeoutError:`**: Emits `event: error` with `{"code": "TIMEOUT", ...}`.
* **`except asyncio.CancelledError:`**: Fires when the client disconnects mid-stream (e.g., `Ctrl + C` or closing a browser tab). Logged and **re-raised** so `asyncio` tears down the task cleanly.
* **`except Exception:`**: Logs full traceback server-side and emits a sanitized `UPSTREAM_ERROR` frame.
* **`X-Accel-Buffering: no`**: Instructs reverse proxies like Nginx not to buffer chunks, ensuring every `yield` flushes immediately.

---

## 4. Verification & Testing

Start the server:
```bash
uv run uvicorn week1_async_agent.app:app --app-dir src --reload
```

### 1. Live SSE Stream (`curl -N` disables output buffering)
```bash
curl -N -X POST http://127.0.0.1:8000/v1/triage/stream \
  -H "Content-Type: application/json" \
  -d '{"message": "Transaction TXN-902 failed during daily reconciliation. Please triage it."}'
```
**Expected wire output:**
```text
event: tool_start
data: {"tool": "lookup_transaction", "input": {"transaction_id": "TXN-902"}}

event: tool_end
data: {"tool": "lookup_transaction", "output": "FAILED | Error: DUPLICATE_IDEMPOTENCY_KEY during reconciliation"}

event: final_report
data: {"transaction_id": "TXN-902", "severity": "HIGH", "root_cause": "...", "recommended_action": "..."}

event: done
data: {"latency_ms": 1840}
```

### 2. Timeout Fault Injection (`504 Gateway Timeout`)
Temporarily set `AGENT_TIMEOUT_SECONDS = 0.2`, save, and run:
```bash
curl -i -X POST http://127.0.0.1:8000/v1/triage \
  -H "Content-Type: application/json" \
  -d '{"message": "Transaction TXN-902 failed. Please triage it."}'
```
**Expected:** `HTTP/1.1 504 Gateway Timeout` in ~200ms. Restore `AGENT_TIMEOUT_SECONDS = 25.0` afterward.

### 3. Client Disconnect Cancellation
Run the `curl -N` command and press `Ctrl + C` mid-stream. Confirm Uvicorn handles the disconnect cleanly without an unhandled crash traceback.

---

## 5. Troubleshooting Log (Day 2 Bugs Resolved)

| Symptom | Root Cause | Fix |
| :--- | :--- | :--- |
| `curl -N /v1/triage/stream` immediately returned `null` | `triage_incident_stream` defined `event_generator()` but omitted `return StreamingResponse(...)`, so Python implicitly returned `None` (serialized as `null`). | Added `return StreamingResponse(event_generator(), media_type="text/event-stream", headers={...})` at the outer function's indentation level. |
| Stream did not emit `on_tool_start` / `on_tool_end` events | Called `triage_agent.astream(...)` (which yields graph state chunks) instead of `triage_agent.astream_events(..., version="v2")`. | Replaced `.astream(` with `.astream_events(`. |
| `tool_end` output streamed `"None"` | Accessed `event["data"].get("raw_output")` instead of `event["data"].get("output")`. | Updated key lookup to `event["data"].get("output")`. |

---

## 6. Next Up (Day 3 Roadmap)
- Extract hardcoded model names, timeouts, and recursion limits into a typed `config.py` using **`pydantic-settings`** (`BaseSettings`).
- Add LangChain v1 middleware: **`ToolRetryMiddleware`** (exponential backoff on transient tool failures) and **`ModelFallbackMiddleware`** (automatic failover from Gemini to a secondary model/provider).