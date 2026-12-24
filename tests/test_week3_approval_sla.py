from datetime import UTC, datetime

import pytest

from week1_async_agent.approval_sla import (
    PendingApprovalItem,
    evaluate_approval_sla,
    parse_checkpoint_timestamp,
    sweep_pending_approvals,
)


def test_parse_checkpoint_timestamp_normalizes_to_utc() -> None:
    dt_z = parse_checkpoint_timestamp("2026-12-24T01:00:00Z")
    dt_offset = parse_checkpoint_timestamp("2026-12-24T06:30:00+05:30")
    assert dt_z.tzinfo == UTC
    assert dt_offset == dt_z


def test_evaluate_approval_sla_boundaries() -> None:
    now = datetime(2026, 12, 24, 1, 0, 0, tzinfo=UTC)

    assert (
        evaluate_approval_sla(
            datetime(2026, 12, 24, 0, 45, 0, tzinfo=UTC),
            now=now,
            escalate_after_seconds=1800,
            expire_after_seconds=3600,
        )
        == "ok"
    )
    assert (
        evaluate_approval_sla(
            datetime(2026, 12, 24, 0, 25, 0, tzinfo=UTC),
            now=now,
            escalate_after_seconds=1800,
            expire_after_seconds=3600,
            already_escalated=False,
        )
        == "escalate"
    )
    assert (
        evaluate_approval_sla(
            datetime(2026, 12, 24, 0, 25, 0, tzinfo=UTC),
            now=now,
            escalate_after_seconds=1800,
            expire_after_seconds=3600,
            already_escalated=True,
        )
        == "ok"
    )
    assert (
        evaluate_approval_sla(
            datetime(2026, 12, 23, 23, 55, 0, tzinfo=UTC),
            now=now,
            escalate_after_seconds=1800,
            expire_after_seconds=3600,
            already_escalated=True,
        )
        == "expire"
    )


def test_evaluate_approval_sla_rejects_bad_thresholds() -> None:
    now = datetime(2026, 12, 24, 1, 0, 0, tzinfo=UTC)
    with pytest.raises(ValueError, match="escalate"):
        evaluate_approval_sla(
            now,
            now=now,
            escalate_after_seconds=3600,
            expire_after_seconds=1800,
        )


@pytest.mark.asyncio
async def test_sweep_pending_approvals_isolates_locks_and_errors() -> None:
    now = datetime(2026, 12, 24, 1, 0, 0, tzinfo=UTC)
    items = [
        PendingApprovalItem("t-ok", "TXN-1", "HIGH", datetime(2026, 12, 24, 0, 50, 0, tzinfo=UTC)),
        PendingApprovalItem("t-esc", "TXN-2", "HIGH", datetime(2026, 12, 24, 0, 20, 0, tzinfo=UTC)),
        PendingApprovalItem(
            "t-exp", "TXN-3", "HIGH", datetime(2026, 12, 23, 23, 50, 0, tzinfo=UTC)
        ),
        PendingApprovalItem(
            "t-locked", "TXN-4", "HIGH", datetime(2026, 12, 23, 23, 45, 0, tzinfo=UTC)
        ),
        PendingApprovalItem(
            "t-boom", "TXN-5", "HIGH", datetime(2026, 12, 23, 23, 40, 0, tzinfo=UTC)
        ),
    ]

    async def fake_escalate(item: PendingApprovalItem) -> bool:
        return True

    async def fake_expire(item: PendingApprovalItem) -> bool:
        if item.thread_id == "t-locked":
            return False
        if item.thread_id == "t-boom":
            raise RuntimeError("db blip")
        return True

    summary = await sweep_pending_approvals(
        items,
        now=now,
        escalate_after_seconds=1800,
        expire_after_seconds=3600,
        escalate_fn=fake_escalate,
        expire_fn=fake_expire,
    )

    assert summary.checked == 5
    assert summary.escalated == ["t-esc"]
    assert summary.expired == ["t-exp"]
    assert summary.skipped_locked == ["t-locked"]
    assert "t-boom" in summary.errors
