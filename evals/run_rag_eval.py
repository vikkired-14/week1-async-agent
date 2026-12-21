import asyncio
from pathlib import Path

from week1_async_agent.db import close_db_pool, get_db_pool, init_db_pool
from week1_async_agent.rag.retriever import hybrid_search_runbooks
from week1_async_agent.rag_eval import evaluate_retriever, load_golden_cases

GOLDEN_PATH = Path(__file__).resolve().parent / "live_rag_cases.json"


async def live_retrieve(query: str, k: int) -> list[str]:
    """Query the hybrid RAG retriever and return ranked source filenames."""
    rows = await hybrid_search_runbooks(query, top_k=k, pool=get_db_pool())
    return [f"{row['doc_id']}#{row['section_title']}" for row in rows]


async def main() -> int:
    cases = load_golden_cases(GOLDEN_PATH)

    await init_db_pool()
    try:
        summary = await evaluate_retriever(
            cases,
            live_retrieve,
            k=2,
            min_recall=0.85,
            min_mrr=0.75,
        )
    finally:
        await close_db_pool()

    print(f"Recall@{summary.k}: {summary.mean_recall_at_k:.4f}")
    print(f"MRR@{summary.k}:    {summary.mean_mrr:.4f}")
    print(f"Gate:     {'PASS' if summary.passed_gate else 'FAIL'}")

    print("\nBy category:")
    for category, (recall, mrr) in summary.category_scores.items():
        print(f"  {category:<22} recall={recall:.4f}  mrr={mrr:.4f}")

    misses = [r for r in summary.results if r.recall_at_k < 1.0 or r.reciprocal_rank < 1.0]
    if misses:
        print("\nCases to inspect:")
        for item in misses:
            print(
                f"  [{item.case_id}] expected={item.expected_sources} "
                f"got={item.retrieved_sources} "
                f"(recall={item.recall_at_k:.2f}, rr={item.reciprocal_rank:.2f})"
            )

    return 0 if summary.passed_gate else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
