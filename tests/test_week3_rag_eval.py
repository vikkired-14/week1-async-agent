import asyncio
from pathlib import Path

import pytest

from week1_async_agent.rag_eval import (
    compute_recall_at_k,
    compute_reciprocal_rank,
    evaluate_retriever,
    load_golden_cases,
)

GOLDEN_PATH = Path(__file__).resolve().parent.parent / "evals" / "golden_rag_cases.json"


def test_metrics_edge_cases() -> None:
    assert compute_recall_at_k(["a.md", "b.md", "c.md"], ["a.md"], k=3) == 1.0
    assert compute_reciprocal_rank(["a.md", "b.md", "c.md"], ["a.md"], k=3) == 1.0

    # Partial hit at rank 2 (1 of 2 expected docs)
    assert compute_recall_at_k(["x.md", "a.md", "b.md"], ["a.md", "b.md"], k=2) == 0.5
    assert compute_reciprocal_rank(["x.md", "a.md", "b.md"], ["a.md", "b.md"], k=2) == 0.5

    # Duplicate chunks must NOT inflate Recall@3 above 0.5
    assert compute_recall_at_k(["a.md", "a.md", "a.md", "b.md"], ["a.md", "b.md"], k=3) == 0.5
    assert compute_reciprocal_rank(["a.md", "a.md", "a.md", "b.md"], ["a.md", "b.md"], k=3) == 1.0

    # Miss and k <= 0 guards
    assert compute_recall_at_k(["x.md", "y.md", "a.md"], ["a.md"], k=2) == 0.0
    assert compute_reciprocal_rank(["x.md", "y.md", "a.md"], ["a.md"], k=2) == 0.0
    assert compute_recall_at_k(["a.md"], ["a.md"], k=0) == 0.0
    assert compute_reciprocal_rank(["a.md"], ["a.md"], k=0) == 0.0


def test_golden_dataset_loads_all_categories() -> None:
    cases = load_golden_cases(GOLDEN_PATH)
    assert len(cases) == 8
    assert {c.category for c in cases} == {
        "exact_error_code",
        "semantic_paraphrase",
        "multi_source",
    }


def test_evaluate_retriever_ci_gate_catches_keyword_only_regression() -> None:
    cases = load_golden_cases(GOLDEN_PATH)

    async def hybrid_retriever(query: str, k: int) -> list[str]:
        q = query.lower()
        hits: list[str] = []
        if any(w in q for w in ("duplicate", "billed twice", "reconciliation")):
            hits.append("reconciliation_runbook.md")
        if any(w in q for w in ("503", "timeout", "stopped responding")):
            hits.append("gateway_timeout_runbook.md")
        if any(w in q for w in ("reserve", "settlement", "clearing balance")):
            hits.append("settlement_runbook.md")
        if "chargeback" in q or "dispute" in q:
            hits.append("chargeback_runbook.md")
        return hits[:k]

    async def keyword_only_retriever(query: str, k: int) -> list[str]:
        hits: list[str] = []
        if "DUPLICATE_IDEMPOTENCY_KEY" in query:
            hits.append("reconciliation_runbook.md")
        if "ERR_503_LEDGER_TIMEOUT" in query:
            hits.append("gateway_timeout_runbook.md")
        if "INSUFFICIENT_SETTLEMENT_RESERVE" in query:
            hits.append("settlement_runbook.md")
        return hits[:k]

    async def run() -> None:
        good = await evaluate_retriever(cases, hybrid_retriever, k=3)
        assert good.passed_gate is True
        assert good.mean_recall_at_k == 1.0
        assert good.mean_mrr == 1.0

        bad = await evaluate_retriever(cases, keyword_only_retriever, k=3)
        assert bad.passed_gate is False
        assert bad.category_scores["exact_error_code"] == (1.0, 1.0)
        assert bad.category_scores["semantic_paraphrase"] == (0.0, 0.0)

    asyncio.run(run())


def test_evaluate_retriever_rejects_empty_cases() -> None:
    async def noop(query: str, k: int) -> list[str]:
        return []

    with pytest.raises(ValueError, match="cannot be empty"):
        asyncio.run(evaluate_retriever([], noop))
