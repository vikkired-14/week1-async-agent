# ADR-003: Advisory Thread Locks and Decoupled Pre-Boot Migrations

* **Status:** Accepted
* **Date:** 2026-12-25

## Context

Two concurrency hazards affect production deployments:
1. **Per-thread mutation races:** Simultaneous `/v1/triage`, `/approve`, and `/v1/internal/sla/sweep` calls on the same `thread_id` can corrupt checkpoint state or overwrite a human decision.
2. **Startup DDL races:** Calling `AsyncPostgresSaver.setup()` inside FastAPI's `lifespan` causes catalog lock collisions when multiple workers/pods boot simultaneously, and forces the runtime API to hold schema-altering DB privileges.

## Decision

1. Guard per-thread graph mutations with Postgres session-level `pg_try_advisory_lock` (returning HTTP `409 Conflict` immediately on contention) plus an in-lock `aget_state()` re-check inside the SLA sweeper so stale snapshots never overwrite resolved approvals.
2. Disable startup DDL (`RUN_DB_MIGRATIONS_ON_STARTUP=false`) and execute sorted SQL scripts plus `AsyncPostgresSaver.setup()` in a dedicated one-shot pre-boot `migrate` container (`condition: service_completed_successfully`).

## Consequences & Trade-offs

* **Pros:**
  * Verified under concurrency load test (`10` simultaneous same-thread requests -> `1 x 200 OK`, `9 x 409 Conflict`, `0` errors).
  * Eliminates multi-replica boot DDL races and enables least-privilege DB roles (`migrator` vs. `app_runtime`).
* **Cons & Scaling Path:**
  * **Connection pinning:** Session-scoped advisory locks occupy 1 `AsyncConnectionPool` connection for the full 4–12s LLM call. Beyond ~20 concurrent distinct-thread runs per worker, replace session locks with Redis (`SET NX EX` + Lua compare-and-delete) or a Postgres lease-row table so PgBouncer transaction pooling can be introduced.
  * **Schema evolution:** Idempotent `CREATE TABLE IF NOT EXISTS` scripts handle new tables cleanly, but column renames, `NOT NULL` migrations, and data backfills require graduating the `migrate` container's command to versioned migrations (Alembic or Flyway) with expand-and-contract rollouts.
