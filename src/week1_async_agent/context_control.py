from collections.abc import Sequence
from dataclasses import dataclass

from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.messages.utils import trim_messages


@dataclass(slots=True)
class TokenUsage:
    input_tokens: int
    output_tokens: int
    total_tokens: int
    estimated_cost_usd: float


def trim_thread_messages(
    messages: Sequence[BaseMessage], *, max_tokens: int = 4000
) -> list[BaseMessage]:
    """Keep the system prompt plus the newest full turns inside a token budget."""
    if max_tokens <= 0:
        raise ValueError("max_tokens must be >= 1")
    return list(
        trim_messages(
            list(messages),
            max_tokens=max_tokens,
            strategy="last",
            token_counter="approximate",
            start_on="human",
            include_system=True,
            allow_partial=False,
        )
    )


def extract_token_usage(
    messages: Sequence[BaseMessage],
    *,
    input_cost_per_million: float = 0.0,
    output_cost_per_million: float = 0.0,
) -> TokenUsage:
    """Sum token usage across AIMessage replies and estimate USD cost."""
    input_tokens = 0
    output_tokens = 0
    total_tokens = 0
    for msg in messages:
        if not isinstance(msg, AIMessage) or msg.usage_metadata is None:
            continue
        usage = msg.usage_metadata
        msg_in = usage.get("input_tokens", 0)
        msg_out = usage.get("output_tokens", 0)
        input_tokens += msg_in
        output_tokens += msg_out
        total_tokens += usage.get("total_tokens") or (msg_in + msg_out)
    estimated_cost = (input_tokens / 1_000_000) * input_cost_per_million + (
        output_tokens / 1_000_000
    ) * output_cost_per_million
    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        estimated_cost_usd=round(estimated_cost, 6),
    )
