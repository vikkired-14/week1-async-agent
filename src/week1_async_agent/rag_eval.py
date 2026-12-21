import json
from collections import defaultdict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

RetrieverFn = Callable[[str, int], Awaitable[list[str]]]


@dataclass(slots=True)
class EvalCase:
    case_id: str
    category: str
    query: str
    expected_sources: list[str]


@dataclass(slots=True)
class CaseResult:
    case_id: str
    category: str
    query: str
    expected_sources: list[str]
    retrieved_sources: list[str]
    recall_at_k: float
    reciprocal_rank: float


@dataclass(slots=True)
class EvalSummary:
    k: int
    total_cases: int
    mean_recall_at_k: float
    mean_mrr: float
    passed_gate: bool
    category_scores: dict[str, tuple[float, float]]  # category -> (mean_recall, mean_mrr)
    results: list[CaseResult]


def compute_recall_at_k(
    retrieved_sources: list[str],
    expected_sources: list[str],
    k: int,
) -> float:
    if k <= 0 or not expected_sources:
        return 0.0
    top_k = set(retrieved_sources[:k])
    expected = set(expected_sources)
    return len(top_k & expected) / len(expected)


def compute_reciprocal_rank(
    retrieved_sources: list[str],
    expected_sources: list[str],
    k: int,
) -> float:
    if k <= 0 or not expected_sources:
        return 0.0
    expected = set(expected_sources)
    for rank, source in enumerate(retrieved_sources[:k], start=1):
        if source in expected:
            return 1.0 / rank
    return 0.0


def load_golden_cases(path: Path) -> list[EvalCase]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        EvalCase(
            case_id=str(item["case_id"]),
            category=str(item["category"]),
            query=str(item["query"]),
            expected_sources=[str(s) for s in item["expected_sources"]],
        )
        for item in raw
    ]


def _group_by_category(results: list[CaseResult]) -> dict[str, tuple[float, float]]:
    grouped: dict[str, list[CaseResult]] = defaultdict(list)
    for res in results:
        grouped[res.category].append(res)
    return {
        cat: (
            round(sum(r.recall_at_k for r in items) / len(items), 4),
            round(sum(r.reciprocal_rank for r in items) / len(items), 4),
        )
        for cat, items in sorted(grouped.items())
    }


async def evaluate_retriever(
    cases: list[EvalCase],
    retrieve_fn: RetrieverFn,
    *,
    k: int = 3,
    min_recall: float = 0.85,
    min_mrr: float = 0.75,
) -> EvalSummary:
    if not cases:
        raise ValueError("Evaluation dataset cannot be empty.")

    results: list[CaseResult] = []
    for case in cases:
        retrieved = await retrieve_fn(case.query, k)
        recall = compute_recall_at_k(retrieved, case.expected_sources, k)
        rr = compute_reciprocal_rank(retrieved, case.expected_sources, k)
        results.append(
            CaseResult(
                case.case_id,
                case.category,
                case.query,
                case.expected_sources,
                retrieved_sources=retrieved[:k],
                recall_at_k=recall,
                reciprocal_rank=rr,
            )
        )
    mean_recall = round(sum(r.recall_at_k for r in results) / len(results), 4)
    mean_mrr = round(sum(r.reciprocal_rank for r in results) / len(results), 4)
    passed_gate = mean_recall >= min_recall and mean_mrr >= min_mrr
    return EvalSummary(
        k, 
        len(cases),
        mean_recall,
        mean_mrr,
        passed_gate, 
        _group_by_category(results),
        results
    )


# k: int
#     total_cases: int
#     mean_recall_at_k: float
#     mean_mrr: float
#     passed_gate: bool
#     category_scores: dict[str, tuple[float, float]]  # category -> (mean_recall, mean_mrr)
#     results: list[CaseResult]
