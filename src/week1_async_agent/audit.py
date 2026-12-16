import logging
from typing import Any
from uuid import UUID, uuid4

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from week1_async_agent.agent import TriageReport
from week1_async_agent.config import get_settings
from week1_async_agent.db import get_db_pool

logger = logging.getLogger(__name__)


async def record_audit_log(
    *,
    endpoint: str,
    incident_message: str,
    status: str,
    latency_ms: int,
    report: TriageReport | None = None,
    audit_id: UUID | None = None,
) -> UUID:
    """Persist an immutable triage audit record using the shared Postgres pool."""
    record_id = audit_id or uuid4()
    pool = get_db_pool()
    if pool is None:
        logger.debug("Skipping audit log persistence because DB pool is not initialized")
        return record_id

    settings = get_settings()
    insert_sql = """
                        INSERT INTO triage_audit_log (
                            id, endpoint, incident_message, transaction_id, severity,
                            root_cause, recommended_action, runbook_citations,
                            model_name, status, latency_ms
                        )
                        VALUES (
                            %(id)s, %(endpoint)s, %(incident_message)s, %(transaction_id)s,
                            %(severity)s, %(root_cause)s, %(recommended_action)s,
                            %(runbook_citations)s, %(model_name)s, %(status)s, %(latency_ms)s
                        );
                    """
    params: dict[str, Any] = {
        "id": record_id,
        "endpoint": endpoint,
        "incident_message": incident_message,
        "transaction_id": report.transaction_id if report else None,
        "severity": report.severity if report else None,
        "root_cause": report.root_cause if report else None,
        "recommended_action": report.recommended_action if report else None,
        "runbook_citations": Jsonb(report.runbook_citations if report else []),
        "model_name": settings.primary_model,
        "status": status,
        "latency_ms": latency_ms,
    }

    try:
        async with pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(insert_sql, params)
    except Exception:
        logger.exception("Failed to write triage audit record %s", record_id)
    return record_id


async def list_recent_audits(limit: int = 10) -> list[dict[str, Any]]:
    """Fetch recent triage audit rows for operator inspection."""
    pool = get_db_pool()
    if pool is None:
        logger.debug("Skipping audit log retrieval because DB pool is not initialized")
        return []
    query = """
                  SELECT
                        id::text,
                        endpoint,
                        transaction_id,
                        severity,
                        runbook_citations,
                        model_name,
                        status,
                        latency_ms,
                        created_at
                    FROM triage_audit_log
                    ORDER BY created_at DESC
                    LIMIT %(limit)s;
                  """
    async with pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(query, {"limit": limit})
            return list(await cur.fetchall())
