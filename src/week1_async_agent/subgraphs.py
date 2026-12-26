from collections.abc import Awaitable, Callable, Sequence
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import RetryPolicy

from week1_async_agent.agent import (
    TriageReport,
    TriageState,
    human_approval_node,
    notify_oncall_node,
    policy_check_node,
    route_by_risk,
)
from week1_async_agent.observability import timed_node

NodeFn = Callable[..., Awaitable[dict[str, Any]]]


class RemediationState(TypedDict, total=False):
    """Narrow state contract for the deterministic remediation subgraph (no LLM usage fields)."""

    messages: Annotated[list[AnyMessage], add_messages]
    structured_response: TriageReport | None
    requires_approval: bool


def build_investigation_subgraph(
    *,
    investigate_fn: NodeFn,
    synthesize_fn: NodeFn,
    tools: Sequence[Any],
    tool_retry_policy: RetryPolicy | None = None,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Read-only LLM + tool subgraph: gather evidence and synthesize a structured report."""
    graph: StateGraph[Any] = StateGraph(TriageState)
    graph.add_node("investigate", timed_node("investigate", investigate_fn))
    graph.add_node(
        "tools",
        ToolNode(list(tools), handle_tool_errors=(ValueError,)),
        retry_policy=tool_retry_policy,
    )
    graph.add_node("synthesize", timed_node("synthesize", synthesize_fn))

    graph.add_edge(START, "investigate")
    graph.add_conditional_edges(
        "investigate",
        tools_condition,
        {"tools": "tools", END: "synthesize"},
    )
    graph.add_edge("tools", "investigate")
    graph.add_edge("synthesize", END)

    # Compile without a checkpointer so a parent graph's checkpointer propagates cleanly.
    return graph.compile(checkpointer=None)


def build_remediation_subgraph(
    *,
    policy_fn: NodeFn = policy_check_node,
    notify_fn: NodeFn = notify_oncall_node,
    approval_fn: NodeFn = human_approval_node,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Deterministic governance subgraph: enforce risk policy, alert on-call, and gate HITL."""
    graph: StateGraph[Any] = StateGraph(RemediationState)
    graph.add_node("policy_check", timed_node("policy_check", policy_fn))
    graph.add_node("notify_oncall", timed_node("notify_oncall", notify_fn))
    graph.add_node("human_approval", timed_node("human_approval", approval_fn))
    graph.add_edge(START, "policy_check")
    graph.add_conditional_edges(
        "policy_check",
        route_by_risk,
        {"human_approval": "notify_oncall", "end": END},
    )
    graph.add_edge("notify_oncall", "human_approval")
    graph.add_edge("human_approval", END)
    return graph.compile(checkpointer=None)


def build_composed_triage_graph(
    *,
    investigation_subgraph: CompiledStateGraph[Any, Any, Any, Any],
    remediation_subgraph: CompiledStateGraph[Any, Any, Any, Any],
    checkpointer: Any = None,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Compose investigation and remediation subgraphs under one parent checkpointer."""
    parent: StateGraph[Any] = StateGraph(TriageState)
    parent.add_node("investigation", investigation_subgraph)
    parent.add_node("remediation", remediation_subgraph)

    parent.add_edge(START, "investigation")
    parent.add_edge("investigation", "remediation")
    parent.add_edge("remediation", END)

    return parent.compile(checkpointer=checkpointer)
