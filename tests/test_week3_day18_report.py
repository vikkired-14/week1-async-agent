import asyncio
import json
from pathlib import Path

from week1_async_agent.gen_eval import (
    AgentOutput,
    GenEvalCase,
    evaluate_generation,
    find_regressions,
    save_gen_report,
)


def test_save_gen_report_writes_metrics_and_latency(tmp_path: Path) -> None:
    cases = [
        GenEvalCase(
            case_id="c1",
            query="UPSTREAM_503 timeout",
            expected_sources=["reconciliation_runbook.md"],
        )
    ]

    async def fake_agent(query: str) -> AgentOutput:
        await asyncio.sleep(0.01)
        return AgentOutput(
            answer="Follow reconciliation steps.",
            citations=["reconciliation_runbook.md"],
            retrieved_sources=["reconciliation_runbook.md"],
            retrieved_chunks=["Chunk text"],
        )

    async def fake_judge(query: str, answer: str, chunks: list[str]) -> tuple[float, str]:
        return (1.0, "Supported")

    summary = asyncio.run(evaluate_generation(cases, fake_agent, fake_judge))
    out_file = tmp_path / "reports" / "latest.json"
    save_gen_report(summary, out_file, model_name="gemini-3.5-flash-lite")

    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["model_name"] == "gemini-3.5-flash-lite"
    assert loaded["metrics"]["mean_groundedness"] == 1.0
    assert loaded["avg_latency_ms"] >= 5.0
    assert len(loaded["results"]) == 1


def test_find_regressions_respects_tolerance() -> None:
    baseline = {"mean_citation_precision": 1.0, "mean_groundedness": 0.90}
    # Tiny 0.01 dip stays inside 0.02 tolerance
    assert (
        find_regressions(baseline, {"mean_citation_precision": 0.99, "mean_groundedness": 0.90})
        == []
    )
    # 0.10 drop triggers regression warning
    flagged = find_regressions(
        baseline, {"mean_citation_precision": 1.0, "mean_groundedness": 0.80}
    )
    assert len(flagged) == 1
    assert "mean_groundedness" in flagged[0]
