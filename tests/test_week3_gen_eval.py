import asyncio
from pathlib import Path

from week1_async_agent.gen_eval import (
    AgentOutput,
    compute_citation_precision,
    compute_citation_recall,
    evaluate_generation,
    load_generation_cases,
)

GEN_CASES_PATH = Path(__file__).resolve().parent.parent / "evals" / "generation_cases.json"


def _mock_sources_for(query: str) -> list[str]:
    q = query.lower()
    sources: list[str] = []
    if any(w in q for w in ("upstream_503", "reconciliation", "duplicate")):
        sources.append("reconciliation_runbook.md")
    if any(w in q for w in ("reason_code_10_4", "charge dispute")):
        sources.append("chargeback_runbook.md")
    if "webhook" in q:
        sources.append("webhook_delivery_runbook.md")
    return sources


def test_citation_metric_edge_cases() -> None:
    assert compute_citation_precision(["a.md"], ["a.md", "b.md"]) == 1.0
    # Phantom citation ("ghost.md" was never retrieved)
    assert compute_citation_precision(["a.md", "ghost.md"], ["a.md"]) == 0.5
    assert compute_citation_precision([], ["a.md"]) == 0.0
    assert compute_citation_recall(["a.md"], ["a.md", "b.md"]) == 0.5


def test_generation_gate_passes_grounded_and_abstaining_agent() -> None:
    cases = load_generation_cases(GEN_CASES_PATH)

    async def good_agent(query: str) -> AgentOutput:
        sources = _mock_sources_for(query)
        if not sources:
            return AgentOutput(
                answer="No operational runbook covers this incident. Escalating to on-call.",
                citations=[],
                retrieved_sources=[],
                retrieved_chunks=[],
                abstained=True,
            )
        return AgentOutput(
            answer="Follow the verified runbook remediation steps.",
            citations=sources,
            retrieved_sources=sources,
            retrieved_chunks=[f"Chunk text from {s}" for s in sources],
            abstained=False,
        )

    async def strict_judge(query: str, answer: str, chunks: list[str]) -> tuple[float, str]:
        return (1.0, "All steps supported by retrieved chunks.")

    summary = asyncio.run(evaluate_generation(cases, good_agent, strict_judge))
    assert summary.passed_gate is True
    assert summary.in_scope_cases == 4
    assert summary.out_of_scope_cases == 2
    assert summary.mean_citation_precision == 1.0
    assert summary.mean_citation_recall == 1.0
    assert summary.mean_groundedness == 1.0
    assert summary.abstention_accuracy == 1.0


def test_generation_gate_catches_phantom_citations_hallucinations_and_bluffing() -> None:
    cases = load_generation_cases(GEN_CASES_PATH)

    async def phantom_citation_agent(query: str) -> AgentOutput:
        sources = _mock_sources_for(query)
        if not sources:
            return AgentOutput(
                answer="Escalating.",
                citations=[],
                retrieved_sources=[],
                retrieved_chunks=[],
                abstained=True,
            )
        return AgentOutput(
            answer="Apply runbook steps.",
            citations=[*sources, "invented_pci_runbook.md"],
            retrieved_sources=sources,
            retrieved_chunks=["Real chunk"],
            abstained=False,
        )

    async def bluffing_agent(query: str) -> AgentOutput:
        sources = _mock_sources_for(query) or ["reconciliation_runbook.md"]
        return AgentOutput(
            answer="Run manual database override immediately.",
            citations=sources,
            retrieved_sources=sources,
            retrieved_chunks=["Real chunk"],
            abstained=False,
        )

    async def passing_judge(query: str, answer: str, chunks: list[str]) -> tuple[float, str]:
        return (1.0, "Grounded")

    async def failing_judge(query: str, answer: str, chunks: list[str]) -> tuple[float, str]:
        return (0.2, "Answer invents manual override not present in chunks.")

    # 1. Phantom citation caught deterministically
    phantom = asyncio.run(evaluate_generation(cases, phantom_citation_agent, passing_judge))
    assert phantom.passed_gate is False
    assert phantom.mean_citation_precision < 0.95

    # 2. Bluffing on out-of-scope + hallucinated advice caught together
    bluff = asyncio.run(evaluate_generation(cases, bluffing_agent, failing_judge))
    assert bluff.passed_gate is False
    assert bluff.abstention_accuracy == 0.0
    assert bluff.mean_groundedness == 0.2
