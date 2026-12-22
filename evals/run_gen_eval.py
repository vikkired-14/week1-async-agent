import asyncio
import json
import re
from pathlib import Path
from typing import Any
from uuid import uuid4

from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

from week1_async_agent.agent import build_triage_graph
from week1_async_agent.config import get_settings
from week1_async_agent.db import close_db_pool, init_db_pool
from week1_async_agent.gen_eval import (
    AgentOutput,
    evaluate_generation,
    find_regressions,
    load_generation_cases,
    save_gen_report,
)

GEN_CASES_PATH = Path(__file__).resolve().parent / "generation_cases.json"
REPORTS_DIR = Path(__file__).resolve().parent / "reports"
REPORT_PATH = REPORTS_DIR / "latest.json"
BASELINE_PATH = REPORTS_DIR / "baseline.json"

_CHUNK_PATTERN = re.compile(
    r'<runbook_chunk\s+source="([^"]+)"[^>]*>(.*?)</runbook_chunk>',
    flags=re.DOTALL,
)


class GroundednessVerdict(BaseModel):
    score: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "1.0 if every remediation step, error code, and SLA in ANSWER is "
            "directly supported by CHUNKS; 0.5 if partially supported; "
            "0.0 if key steps are fabricated or contradict CHUNKS."
        ),
    )
    reason: str = Field(
        description="One concise sentence naming any unsupported claim, or confirming full support."
    )


def _normalize_citation(raw: str) -> str:
    match = re.search(r"[\w.-]+\.md\b", raw)
    return match.group(0) if match else raw.strip()


def _extract_retrieved_from_messages(
    messages: list[BaseMessage],
) -> tuple[list[str], list[str]]:
    """Parse doc_ids and chunk texts emitted by search_runbooks ToolMessages."""
    sources: list[str] = []
    chunks: list[str] = []
    for msg in messages:
        if not isinstance(msg, ToolMessage):
            continue
        text = msg.content if isinstance(msg.content, str) else str(msg.content)
        for doc_id, body in _CHUNK_PATTERN.findall(text):
            sources.append(doc_id.strip())
            chunks.append(f"[{doc_id.strip()}]\n{body.strip()}")
    return sources, chunks


def _build_judge_fn() -> Any:
    model_name = get_settings().primary_model.removeprefix("google_genai:")
    judge_llm = ChatGoogleGenerativeAI(
        model=model_name,
    ).with_structured_output(GroundednessVerdict)

    async def gemini_groundedness_judge(
        query: str,
        answer: str,
        retrieved_chunks: list[str],
    ) -> tuple[float, str]:
        if not retrieved_chunks:
            return (0.0, "Agent answered without retrieving any runbook chunks.")

        chunks_block = "\n\n---\n\n".join(retrieved_chunks)
        prompt = (
            "You are a strict fintech SRE evaluator grading groundedness.\n"
            "Check whether EVERY remediation step, threshold, SLA, and error code "
            "in ANSWER is strictly supported by RETRIEVED_CHUNKS.\n"
            "Do not reward outside knowledge. Penalize invented steps or numbers.\n\n"
            f"INCIDENT QUERY:\n{query}\n\n"
            f"RETRIEVED_CHUNKS:\n{chunks_block}\n\n"
            f"ANSWER:\n{answer}"
        )
        raw = await judge_llm.ainvoke(prompt)
        verdict = GroundednessVerdict.model_validate(raw)
        return round(verdict.score, 4), verdict.reason

    return gemini_groundedness_judge


def _build_agent_fn(graph: Any) -> Any:
    async def live_agent(query: str) -> AgentOutput:
        # Use a unique thread_id per case so checkpoint state never leaks between cases.
        config = {"configurable": {"thread_id": f"gen-eval-{uuid4()}"}}

        # --- ADAPTER SEAM: align input keys & report fields to your graph state ---
        state = await graph.ainvoke(
            {"messages": [HumanMessage(content=query)]},
            config=config,
        )
        messages: list[BaseMessage] = state.get("messages", [])
        retrieved_sources, retrieved_chunks = _extract_retrieved_from_messages(messages)

        report = state.get("structured_response")
        if report is None:
            # Fallback if the graph stores final text on the last AIMessage
            answer_text = str(messages[-1].content) if messages else ""
            citations: list[str] = []
            abstained = False
        else:
            answer_text = f"{report.root_cause}\n{report.recommended_action}"
            citations = [_normalize_citation(c) for c in report.runbook_citations]
            abstained = bool(getattr(report, "abstained", False)) or (
                not citations and "no matching runbook" in answer_text.lower()
            )
        # --------------------------------------------------------------------------
        # print(
        #     f"  DEBUG report_present={report is not None} "
        #     f"citations={citations} retrieved={retrieved_sources}"
        #      )

        return AgentOutput(
            answer=answer_text,
            citations=citations,
            retrieved_sources=retrieved_sources,
            retrieved_chunks=retrieved_chunks,
            abstained=abstained,
        )

    return live_agent


async def main() -> int:
    cases = load_generation_cases(GEN_CASES_PATH)

    await init_db_pool()
    try:
        # --- ADAPTER SEAM: build/import your compiled LangGraph agent ---
        # Tip: pass MemorySaver() here instead of PostgresSaver so eval runs
        # don't clutter your production checkpoints table.
        from langgraph.checkpoint.memory import MemorySaver

        # from week1_async_agent.agent import build_triage_graph  # adjust import path

        graph = build_triage_graph(checkpointer=MemorySaver())
        # ----------------------------------------------------------------

        summary = await evaluate_generation(
            cases,
            _build_agent_fn(graph),
            _build_judge_fn(),
            min_citation_precision=0.95,
            min_citation_recall=0.85,
            min_groundedness=0.85,
            min_abstention_accuracy=1.0,
        )
    finally:
        await close_db_pool()

    print(
        f"Cases: {summary.total_cases} "
        f"(in-scope={summary.in_scope_cases}, out-of-scope={summary.out_of_scope_cases})"
    )
    print(f"Citation Precision:  {summary.mean_citation_precision:.4f}")
    print(f"Citation Recall:     {summary.mean_citation_recall:.4f}")
    print(f"Groundedness (LLM):  {summary.mean_groundedness:.4f}")
    print(f"Abstention Accuracy: {summary.abstention_accuracy:.4f}")
    print(f"Gate:                {'PASS' if summary.passed_gate else 'FAIL'}")

    print("\nPer-case details:")
    for r in summary.results:
        if r.should_abstain:
            status = "PASS" if r.abstention_correct else "FAIL"
            print(f"  [{r.case_id}] OOS {status} (abstained={r.abstained}) | {r.judge_reason}")
        else:
            print(
                f"  [{r.case_id}] prec={r.citation_precision:.2f} "
                f"rec={r.citation_recall:.2f} "
                f"ground={r.groundedness:.2f} | {r.judge_reason}"
            )

    current_report = save_gen_report(
        summary,
        REPORT_PATH,
        model_name="gemini-3.5-flash-lite",  # or your config.py model field
    )
    print(f"\nAvg Agent Latency:   {current_report['avg_latency_ms']:.1f} ms")
    print(f"Saved report:        {REPORT_PATH}")

    if BASELINE_PATH.exists():
        baseline_data = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
        regressions = find_regressions(baseline_data["metrics"], current_report["metrics"])
        if regressions:
            print("Regressions vs baseline:")
            for item in regressions:
                print(f"  - {item}")
            return 1
    return 0 if summary.passed_gate else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
