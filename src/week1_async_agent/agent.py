from typing import Literal

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from pydantic import BaseModel, Field

load_dotenv()


class TriageReport(BaseModel):
    transaction_id: str = Field(description="The transaction ID investigated")
    severity: Literal["LOW", "MEDIUM", "HIGH"]
    root_cause: str = Field(description="Concise explanation of the failure")
    recommended_action: str


@tool
async def lookup_transaction(transaction_id: str) -> str:
    """Look up status and error logs for a ledger transaction ID (e.g., TXN-902)."""
    mock_ledger = {
        "TXN-901": "SETTLED | Amount: 4500.00 | No errors",
        "TXN-902": "FAILED | Error: DUPLICATE_IDEMPOTENCY_KEY during reconciliation",
    }
    return mock_ledger.get(transaction_id, f"Transaction {transaction_id} not found.")


triage_agent = create_agent(
    model="google_genai:gemini-3.5-flash-lite",
    tools=[lookup_transaction],
    system_prompt=(
        "You are a senior fintech on-call triage assistant. "
        "Always call lookup_transaction before producing your triage report."
    ),
    response_format=TriageReport,
)