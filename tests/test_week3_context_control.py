from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from week1_async_agent.context_control import (
    extract_token_usage,
    trim_thread_messages,
)


def test_trim_thread_messages_keeps_system_and_avoids_orphan_tool_message() -> None:
    messages = [
        SystemMessage(content="You are a fintech triage agent."),
        HumanMessage(content="Old incident TXN-100"),
        AIMessage(
            content="",
            tool_calls=[{"name": "lookup_transaction", "args": {"tx_id": "TXN-100"}, "id": "c1"}],
        ),
        ToolMessage(content="x" * 1200, tool_call_id="c1"),
        HumanMessage(content="Check TXN-901 status."),
        AIMessage(content="TXN-901 is settled."),
    ]
    trimmed = trim_thread_messages(messages, max_tokens=80)

    assert isinstance(trimmed[0], SystemMessage)
    assert isinstance(trimmed[1], HumanMessage)
    assert trimmed[1].content == "Check TXN-901 status."
    assert not any(isinstance(m, ToolMessage) for m in trimmed)


def test_extract_token_usage_sums_ai_messages_and_estimates_cost() -> None:
    messages = [
        HumanMessage(content="Investigate TXN-901"),
        AIMessage(content="Checking...", usage_metadata=None),
        AIMessage(
            content="",
            usage_metadata={"input_tokens": 1000, "output_tokens": 200, "total_tokens": 1200},
        ),
        ToolMessage(content="ok", tool_call_id="c1"),
        AIMessage(
            content="Done.",
            usage_metadata={"input_tokens": 500, "output_tokens": 100, "total_tokens": 600},
        ),
    ]
    # Uses simple dummy rates (1.0 / 2.0 per 1M tokens) to verify the math
    usage = extract_token_usage(
        messages,
        input_cost_per_million=1.0,
        output_cost_per_million=2.0,
    )
    assert usage.input_tokens == 1500
    assert usage.output_tokens == 300
    assert usage.total_tokens == 1800
    assert usage.estimated_cost_usd == 0.0021


def test_extract_token_usage_empty_returns_zeros() -> None:
    usage = extract_token_usage([], input_cost_per_million=1.0, output_cost_per_million=2.0)
    assert usage.input_tokens == 0
    assert usage.output_tokens == 0
    assert usage.total_tokens == 0
    assert usage.estimated_cost_usd == 0.0


def test_extract_token_usage_falls_back_per_message_when_total_missing_or_zero() -> None:
    messages = [
        AIMessage(
            content="",
            usage_metadata={"input_tokens": 1000, "output_tokens": 200, "total_tokens": 1200},
        ),
        AIMessage(
            content="Done.",
            usage_metadata={"input_tokens": 500, "output_tokens": 100, "total_tokens": 0},
        ),
    ]
    usage = extract_token_usage(messages)
    assert usage.input_tokens == 1500
    assert usage.output_tokens == 300
    assert usage.total_tokens == 1800
