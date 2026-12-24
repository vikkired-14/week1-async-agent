import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Literal

logger = logging.getLogger(__name__)

SlaDecision = Literal["ok", "escalate", "expire"]


@dataclass(frozen=True, slots=True)
class PendingApprovalItem:
    thread_id: str
    transaction_id: str
    severity: str
    created_at: datetime
    escalated: bool = False


@dataclass(slots=True)
class SlaSweepSummary:
    checked: int = 0
    escalated: list[str] = field(default_factory=list)
    expired: list[str] = field(default_factory=list)
    skipped_locked: list[str] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)


def parse_checkpoint_timestamp(raw: str) -> datetime:
    """Parse an ISO-8601 checkpoint timestamp (e.g., ending in 'Z') as UTC."""
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def evaluate_approval_sla(
    created_at: datetime,
    *,
    now: datetime,
    escalate_after_seconds: float,
    expire_after_seconds: float,
    already_escalated: bool = False,
) -> SlaDecision:
    """Decide whether a PENDING_APPROVAL thread should stay waiting, escalate, or expire."""
    if not 0 < escalate_after_seconds < expire_after_seconds:
        raise ValueError(
            "Invalid SLA configuration: must have 0 < escalate_after_seconds < expire_after_seconds"
        )
    age_seconds = (now - created_at).total_seconds()
    if age_seconds >= expire_after_seconds:
        return "expire"
    if age_seconds >= escalate_after_seconds and not already_escalated:
        return "escalate"
    return "ok"


async def sweep_pending_approvals(
    items: Sequence[PendingApprovalItem],
    *,
    now: datetime,
    escalate_after_seconds: float,
    expire_after_seconds: float,
    escalate_fn: Callable[[PendingApprovalItem], Awaitable[bool]],
    expire_fn: Callable[[PendingApprovalItem], Awaitable[bool]],
) -> SlaSweepSummary:
    """Run one SLA sweep pass across pending approvals without aborting on one failure.

    Callbacks return True if the action succeeded, or False if the thread was skipped
    because its advisory lock was busy (e.g., a human called /approve concurrently).
    """
    summary = SlaSweepSummary(checked=len(items))
    for item in items:
        decision = evaluate_approval_sla(
            item.created_at,
            now=now,
            escalate_after_seconds=escalate_after_seconds,
            expire_after_seconds=expire_after_seconds,
            already_escalated=item.escalated,
        )
        if decision == "ok":
            continue

        try:
            if decision == "escalate":
                acted = await escalate_fn(item)
                if acted:
                    summary.escalated.append(item.thread_id)
                else:
                    summary.skipped_locked.append(item.thread_id)
            elif decision == "expire":
                acted = await expire_fn(item)
                if acted:
                    summary.expired.append(item.thread_id)
                else:
                    summary.skipped_locked.append(item.thread_id)
        except Exception as exc:
            logger.exception("SLA sweep failed for thread %s (%s)", item.thread_id, decision)
            summary.errors[item.thread_id] = str(exc)

    return summary
