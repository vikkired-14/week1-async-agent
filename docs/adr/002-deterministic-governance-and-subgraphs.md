# ADR-002: Deterministic Governance and Investigation vs. Remediation Subgraphs

* **Status:** Accepted
* **Date:** 2026-12-25

## Context

In fintech remediation, an LLM that hallucinates a lower severity or falls for prompt injection in a transaction memo could bypass human review and authorize unsafe ledger actions. Splitting every step into autonomous LLM-routed micro-agents also adds unnecessary latency and cost when LLM inference already dominates request duration (~11s average).

## Decision

Partition the LangGraph workflow into two composable subgraphs with a single parent checkpointer:

1. **`investigation` subgraph (probabilistic, read-only):** Runs Gemini tool calls (`lookup_transaction`, `search_runbooks`) and synthesizes a typed `TriageReport`.
2. **`remediation` subgraph (100% deterministic, zero LLM calls):** Evaluates `HIGH_RISK_ERROR_CODES` exclusively against non-runbook `ToolMessage` evidence, dispatches on-call alerts, and pauses via LangGraph `interrupt()` for human approval.

Compile child subgraphs with `checkpointer=None` so the parent graph's `AsyncPostgresSaver` owns one unified persistence timeline. Unresolved high-risk approvals expire **fail-closed (`REJECTED`)** via the SLA sweeper.

## Consequences & Trade-offs

* **Pros:**
  * Policy enforcement is deterministic (`100%` offline policy-eval accuracy) and immune to prompt-injection downgrades or runbook-text false positives.
  * Each subgraph can be unit-tested, audited, and evolved independently (e.g., swapping LLM providers without touching compliance code).
  * Avoids multi-agent supervisor routing hops and ping-pong failure modes.
* **Cons & Scaling Path:**
  * High-risk incidents incur human-review latency rather than instant auto-remediation—an intentional safety trade-off for payment ledgers.
  * Switching streaming endpoints to composed parent graphs requires handling subgraph state deltas (`subgraphs=True` or message-count slicing) carefully to avoid token double-counting.
