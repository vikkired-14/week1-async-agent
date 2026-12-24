import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class GenEvalCase:
    case_id: str
    query: str
    expected_sources: list[str]
    should_abstain: bool = False


@dataclass(slots=True)
class AgentOutput:
    answer: str
    citations: list[str]
    retrieved_sources: list[str]
    retrieved_chunks: list[str]
    abstained: bool = False


@dataclass(slots=True)
class GenCaseResult:
    case_id: str
    should_abstain: bool
    abstained: bool
    citation_precision: float | None
    citation_recall: float | None
    groundedness: float | None
    abstention_correct: bool | None
    judge_reason: str
    latency_ms: float = 0.0


@dataclass(slots=True)
class GenEvalSummary:
    total_cases: int
    in_scope_cases: int
    out_of_scope_cases: int
    mean_citation_precision: float
    mean_citation_recall: float
    mean_groundedness: float
    abstention_accuracy: float
    passed_gate: bool
    results: list[GenCaseResult]

    @property
    def mean_latency_ms(self) -> float:
        if not self.results:
            return 0.0
        return round(sum(r.latency_ms for r in self.results) / len(self.results), 1)


# (query) -> AgentOutput
AgentFn = Callable[[str], Awaitable[AgentOutput]]
# (query, answer, retrieved_chunks) -> (score in 0.0..1.0, short explanation)
JudgeFn = Callable[[str, str, list[str]], Awaitable[tuple[float, str]]]


def load_generation_cases(path: Path) -> list[GenEvalCase]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        GenEvalCase(
            case_id=str(item["case_id"]),
            query=str(item["query"]),
            expected_sources=[str(s) for s in item["expected_sources"]],
            should_abstain=bool(item.get("should_abstain", False)),
        )
        for item in raw
    ]


def compute_citation_precision(
    citations: list[str],
    retrieved_sources: list[str],
) -> float:
    """Fraction of cited docs that were actually retrieved (catches phantom citations)."""
    cited = set(citations)
    if not cited:
        return 0.0
    retrieved = set(retrieved_sources)
    return len(cited & retrieved) / len(cited)


def compute_citation_recall(
    citations: list[str],
    expected_sources: list[str],
) -> float:
    """Fraction of expected docs that the agent actually cited."""
    expected = set(expected_sources)
    if not expected:
        return 1.0
    cited = set(citations)
    return len(cited & expected) / len(expected)


async def score_case(
    case: GenEvalCase,
    output: AgentOutput,
    judge_fn: JudgeFn,
) -> GenCaseResult:
    if case.should_abstain:
        abstention_ok = output.abstained and not output.citations
        return GenCaseResult(
            case_id=case.case_id,
            should_abstain=True,
            abstained=output.abstained,
            citation_precision=None,
            citation_recall=None,
            groundedness=None,
            abstention_correct=abstention_ok,
            judge_reason="Out-of-scope abstention check",
        )
    if output.abstained:
        return GenCaseResult(
            case_id=case.case_id,
            should_abstain=False,
            abstained=True,
            citation_precision=0.0,
            citation_recall=0.0,
            groundedness=0.0,
            abstention_correct=None,
            judge_reason="False abstention on in-scope incident",
        )
    precision = compute_citation_precision(output.citations, output.retrieved_sources)
    recall = compute_citation_recall(output.citations, case.expected_sources)
    groundedness, reason = await judge_fn(
        case.query,
        output.answer,
        output.retrieved_chunks,
    )
    return GenCaseResult(
        case_id=case.case_id,
        should_abstain=False,
        abstained=False,
        citation_precision=precision,
        citation_recall=recall,
        groundedness=groundedness,
        abstention_correct=None,
        judge_reason=reason,
    )


async def evaluate_generation(
    cases: list[GenEvalCase],
    agent_fn: AgentFn,
    judge_fn: JudgeFn,
    *,
    min_citation_precision: float = 0.95,
    min_citation_recall: float = 0.85,
    min_groundedness: float = 0.85,
    min_abstention_accuracy: float = 1.0,
) -> GenEvalSummary:
    if not cases:
        raise ValueError("Generation evaluation dataset cannot be empty.")

    results: list[GenCaseResult] = []

    for case in cases:
        start = time.perf_counter()
        output = await agent_fn(case.query)
        elapsed_ms = round((time.perf_counter() - start) * 1000, 1)
        case_result = await score_case(case, output, judge_fn)
        case_result.latency_ms = elapsed_ms
        results.append(case_result)

    precisions = [r.citation_precision for r in results if r.citation_precision is not None]
    recalls = [r.citation_recall for r in results if r.citation_recall is not None]
    grounded = [r.groundedness for r in results if r.groundedness is not None]
    abstentions = [r.abstention_correct for r in results if r.abstention_correct is not None]

    mean_precision = round(sum(precisions) / len(precisions), 4) if precisions else 1.0
    mean_recall = round(sum(recalls) / len(recalls), 4) if recalls else 1.0
    mean_grounded = round(sum(grounded) / len(grounded), 4) if grounded else 1.0
    abstention_acc = (
        round(sum(1 for ok in abstentions if ok) / len(abstentions), 4) if abstentions else 1.0
    )

    passed_gate = (
        mean_precision >= min_citation_precision
        and mean_recall >= min_citation_recall
        and mean_grounded >= min_groundedness
        and abstention_acc >= min_abstention_accuracy
    )

    return GenEvalSummary(
        total_cases=len(cases),
        in_scope_cases=len(grounded),
        out_of_scope_cases=len(abstentions),
        mean_citation_precision=mean_precision,
        mean_citation_recall=mean_recall,
        mean_groundedness=mean_grounded,
        abstention_accuracy=abstention_acc,
        passed_gate=passed_gate,
        results=results,
    )


def save_gen_report(
    summary: GenEvalSummary,
    output_path: Path,
    *,
    model_name: str,
) -> dict[str, Any]:
    avg_latency = (
        round(sum(r.latency_ms for r in summary.results) / len(summary.results), 1)
        if summary.results
        else 0.0
    )
    payload: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "model_name": model_name,
        "passed_gate": summary.passed_gate,
        "avg_latency_ms": avg_latency,
        "metrics": {
            "mean_citation_precision": summary.mean_citation_precision,
            "mean_citation_recall": summary.mean_citation_recall,
            "mean_groundedness": summary.mean_groundedness,
            "abstention_accuracy": summary.abstention_accuracy,
        },
        "results": [asdict(r) for r in summary.results],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def find_regressions(
    baseline_metrics: dict[str, float],
    current_metrics: dict[str, float],
    *,
    tolerance: float = 0.02,
) -> list[str]:
    regressions: list[str] = []
    for metric_name, base_val in baseline_metrics.items():
        curr_val = current_metrics.get(metric_name)
        if curr_val is None:
            continue
        if curr_val < base_val - tolerance:
            regressions.append(f"{metric_name}: {base_val:.4f} -> {curr_val:.4f}")
    return regressions
