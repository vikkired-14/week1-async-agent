CREATE TABLE IF NOT EXISTS pending_approvals (
    thread_id TEXT PRIMARY KEY,
    transaction_id TEXT NOT NULL,
    severity TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    escalated_at TIMESTAMPTZ,
    resolved_at TIMESTAMPTZ,
    resolution TEXT
);

CREATE INDEX IF NOT EXISTS idx_pending_approvals_open
ON pending_approvals (created_at)
WHERE resolved_at IS NULL;
