import asyncio
import logging
from typing import Literal

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import ModelFallbackMiddleware, ToolRetryMiddleware
from langchain.tools import tool
from pydantic import BaseModel, Field

from week1_async_agent.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()
load_dotenv()


# In-memory counter to simulate a transient downstream DB failure on TXN-503
_flaky_attempts: dict[str, int] = {}


class TriageReport(BaseModel):
    transaction_id: str = Field(description="The transaction ID investigated")
    severity: Literal["LOW", "MEDIUM", "HIGH"]
    root_cause: str = Field(description="Concise explanation of the failure")
    recommended_action: str


@tool
async def lookup_transaction(transaction_id: str) -> str:
    """Look up status and error logs for a ledger transaction ID (e.g., TXN-902)."""
    txn_id = transaction_id.strip().upper()
    await asyncio.sleep(0.5)  # Simulate network latency

    if txn_id == "TXN-503":
        # Simulate a transient downstream DB failure on TXN-503
        attempt = _flaky_attempts.get(txn_id, 0) + 1
        _flaky_attempts[txn_id] = attempt
        if attempt % 2 == 1:
            logger.warning(
                "Simulated transient ledger failure for %s (attempt %d)", txn_id, attempt
            )
            raise ConnectionError("Ledger read replica temporarily unavailable (503)")
        return "FAILED | Error: GATEWAY_SETTLEMENT_TIMEOUT (recovered after transient DB retry)"
    mock_ledger = {
        "TXN-901": "SETTLED | Amount: 4500.00 | No errors",
        "TXN-902": "FAILED | Error: DUPLICATE_IDEMPOTENCY_KEY during reconciliation",
    }
    return mock_ledger.get(txn_id, f"Transaction {transaction_id} not found.")


def build_triage_agent():
    """Factory that constructs the agent from active environment configuration."""
    return create_agent(
        model=settings.primary_model,
        tools=[lookup_transaction],
        middleware=[
            ToolRetryMiddleware(
                max_retries=settings.tool_max_retries,
                backoff_factor=2.0,
                initial_delay=0.5,
                retry_on=(ConnectionError, TimeoutError),
            ),
            ModelFallbackMiddleware(settings.fallback_model),
        ],
        system_prompt=(
            "You are a senior fintech on-call triage assistant. "
            "Always call lookup_transaction before producing your triage report."
        ),
        response_format=TriageReport,
    )


triage_agent = build_triage_agent()
