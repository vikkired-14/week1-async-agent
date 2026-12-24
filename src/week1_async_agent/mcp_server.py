import argparse
import logging
import sys
from typing import Any

from mcp.server import MCPServer

from week1_async_agent.agent import HIGH_RISK_ERROR_CODES, lookup_transaction
from week1_async_agent.db import get_db_pool
from week1_async_agent.rag.retriever import hybrid_search_runbooks

# MCP stdio reserves stdout strictly for JSON-RPC frames; log to stderr only.
logging.basicConfig(stream=sys.stderr, level=logging.INFO)
logger = logging.getLogger(__name__)

mcp = MCPServer(
    name="fintech-triage-tools",
    instructions=(
        "Read-only fintech transaction ledger and incident runbook retrieval tools "
        "for payment triage agents."
    ),
)


@mcp.tool(name="lookup_transaction")
async def mcp_lookup_transaction(transaction_id: str) -> str:
    """Look up a payment transaction status and error code by ID (e.g., TXN-902)."""
    cleaned = transaction_id.strip()
    if not cleaned:
        raise ValueError("transaction_id must not be empty.")
    result: Any = await lookup_transaction.ainvoke({"transaction_id": cleaned})
    return str(result)


@mcp.tool(name="search_runbooks")
async def mcp_search_runbooks(query: str, top_k: int = 3) -> list[dict[str, Any]]:
    """Search fintech incident runbooks using hybrid pgvector + Postgres FTS with RRF."""
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("query must not be empty.")
    if not (1 <= top_k <= 5):
        raise ValueError("top_k must be between 1 and 5.")
    rows = await hybrid_search_runbooks(cleaned, top_k=top_k, pool=get_db_pool())
    return [
        {
            "doc_id": str(row.get("doc_id", "")),
            "title": str(
                row.get("title") or row.get("section_title") or row.get("source_path") or ""
            ),
            "content": str(row.get("content", "")),
            "rrf_score": float(row.get("rrf_score", 0.0)),
        }
        for row in rows
    ]


@mcp.resource("triage://policy/high-risk-codes")
def high_risk_error_codes_resource() -> str:
    """Expose deterministic high-risk error codes that require human approval."""
    return "\n".join(sorted(HIGH_RISK_ERROR_CODES))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Fintech Triage MCP server.")
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http"),
        default="stdio",
        help="Transport: stdio for local IDE/CLI hosts, streamable-http for remote services.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()

    if args.transport == "streamable-http":
        mcp.run(transport="streamable-http", host=args.host, port=args.port)
    else:
        mcp.run()


if __name__ == "__main__":
    main()
