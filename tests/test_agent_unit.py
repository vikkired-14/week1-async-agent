# to test your Pydantic contract and lookup_transaction directly without an LLM:
import pytest
from pydantic import ValidationError

from week1_async_agent.agent import TriageReport, lookup_transaction


def test_triage_report_accepts_valid_payload():
    report = TriageReport(
        transaction_id="TXN-902",
        severity="HIGH",
        root_cause="Duplicate idempotency key during reconciliation",
        recommended_action="Deduplicate batch job and replay settlement",
    )
    assert report.severity == "HIGH"


def test_triage_report_rejects_invalid_severity():
    with pytest.raises(ValidationError):
        TriageReport(
            transaction_id="TXN-902",
            severity="CRITICAL",  # Not in Literal["LOW", "MEDIUM", "HIGH"]
            root_cause="Unknown",
            recommended_action="Escalate",
        )


async def test_lookup_transaction_normalizes_case_and_whitespace():
    result = await lookup_transaction.ainvoke({"transaction_id": "  txn-902  "})
    assert "DUPLICATE_IDEMPOTENCY_KEY" in result


async def test_lookup_transaction_returns_not_found_for_unknown_id():
    result = await lookup_transaction.ainvoke({"transaction_id": "TXN-999"})
    assert result == "Transaction TXN-999 not found."


async def test_lookup_transaction_flaky_id_fails_then_recovers():
    with pytest.raises(ConnectionError, match="503"):
        await lookup_transaction.ainvoke({"transaction_id": "TXN-503"})

    recovered = await lookup_transaction.ainvoke({"transaction_id": "TXN-503"})
    assert "GATEWAY_SETTLEMENT_TIMEOUT" in recovered
