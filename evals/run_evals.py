import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

from week1_async_agent.agent import TriageReport, triage_agent
from week1_async_agent.db import close_db_pool, get_db_pool, init_db_pool
from week1_async_agent.rag.retriever import hybrid_search_runbooks

DATASET_PATH = Path(__file__).resolve().parent / "golden_dataset.jsonl"


def load_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for line in DATASET_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            cases.append(json.loads(line))
    return cases


async def evaluate_retrieval(cases: list[dict[str, Any]]) -> bool:
    pool = get_db_pool()
    hits = 0
    reciprocal_ranks: list[float] = []
    print("\n=== 1. Hybrid RAG Retrieval Evaluation (Top-3) ===")
    for case in cases:
        results = await hybrid_search_runbooks(case["query"], top_k=3, pool=pool)
        ranked_ids = [row["id"] for row in results]
        expected = case["expected_chunk_id"]

        if expected in ranked_ids:
            rank = ranked_ids.index(expected) + 1
            hits += 1
            reciprocal_ranks.append(1.0 / rank)
            status = f"PASS (rank={rank})"
        else:
            reciprocal_ranks.append(0.0)
            status = f"FAIL (got={ranked_ids})"

        print(f"  [{case['id']}] {status} | query={case['query']!r}")
    total = len(cases)
    recall_at_3 = hits / total if total else 0.0
    mrr = sum(reciprocal_ranks) / total if total else 0.0
    print(f"\n  Summary -> Recall@3: {recall_at_3:.2%} ({hits}/{total}) | MRR: {mrr:.3f}")
    return recall_at_3 >= 1.0


async def evaluate_agent(cases: list[dict[str, Any]]) -> bool:
    passed = 0

    print("\n=== 2. End-to-End Agent Grounding & Hallucination Evaluation ===")
    for case in cases:
        started = time.perf_counter()
        result = await triage_agent.ainvoke(
            {"messages": [{"role": "user", "content": case["message"]}]},
            config={"recursion_limit": 8},
        )
        latency_ms = int((time.perf_counter() - started) * 1000)
        report: TriageReport = result["structured_response"]

        errors: list[str] = []
        if report.severity != case["expected_severity"]:
            errors.append(f"severity={report.severity} != {case['expected_severity']}")

        expected_cite = case["expected_citation_substr"]
        joined_cites = " | ".join(report.runbook_citations)
        if expected_cite is None:
            if report.runbook_citations:
                errors.append(f"unexpected citations: {report.runbook_citations}")
        elif expected_cite not in joined_cites:
            errors.append(f"missing citation {expected_cite!r} in {report.runbook_citations}")

        combined_text = f"{report.root_cause} {report.recommended_action}".lower()
        if case["must_contain"].lower() not in combined_text:
            errors.append(f"missing phrase {case['must_contain']!r}")

        if not errors:
            passed += 1
            print(f"  [{case['id']}] PASS ({latency_ms}ms) | severity={report.severity}")
        else:
            print(f"  [{case['id']}] FAIL ({latency_ms}ms) | {'; '.join(errors)}")

    total = len(cases)
    print(f"\n  Summary -> Agent Grounding Pass Rate: {passed}/{total}")
    return passed == total


async def main(mode: str) -> int:
    cases = load_cases()
    retrieval_cases = [c for c in cases if c["type"] == "retrieval"]
    agent_cases = [c for c in cases if c["type"] == "agent"]

    await init_db_pool()
    try:
        rag_ok = await evaluate_retrieval(retrieval_cases)
        agent_ok = True if mode == "rag" else await evaluate_agent(agent_cases)
    finally:
        await close_db_pool()

    return 0 if (rag_ok and agent_ok) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Week 1 RAG & Agent Evals")
    parser.add_argument("--mode", choices=["rag", "all"], default="all")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(main(args.mode)))
