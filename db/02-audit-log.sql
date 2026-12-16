CREATE TABLE IF NOT EXISTS triage_audit_log (
    id                UUID PRIMARY KEY,
    endpoint          TEXT NOT NULL,
    incident_message  TEXT NOT NULL,
    transaction_id    TEXT,
    severity          TEXT,
    root_cause        TEXT,
    recommended_action TEXT,
    runbook_citations JSONB NOT NULL DEFAULT '[]'::jsonb,
    model_name        TEXT NOT NULL,
    status            TEXT NOT NULL,
    latency_ms        INTEGER NOT NULL,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_audit_created_at
    ON triage_audit_log (created_at DESC);

CREATE INDEX IF NOT EXISTS idx_audit_transaction_id
    ON triage_audit_log (transaction_id);
