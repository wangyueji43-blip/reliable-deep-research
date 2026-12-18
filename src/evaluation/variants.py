"""Comparable graph variants used by the evaluation suite."""

from dataclasses import dataclass
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from reliable_research.graph import research_graph
from reliable_research.nodes import (
    create_brief_node,
    search_node,
    write_report_node,
)
from reliable_research.state import (
    ResearchInputState,
    ResearchOutputState,
    ResearchState,
    RunStatus,
)


@dataclass(frozen=True)
class EvaluationVariant:
    """One graph architecture and its runtime policy."""

    name: str
    graph: CompiledStateGraph
    config_overrides: dict[str, Any]
    description: str


def route_after_linear_brief(
    state: ResearchState,
) -> str:
    """Stop when planning failed; otherwise perform search."""

    if state.get("run_status") == RunStatus.FAILED:
        return "end"

    return "search"


def route_after_linear_search(
    state: ResearchState,
) -> str:
    """Write a report when at least one source was collected."""

    if not state.get("sources", []):
        return "end"

    return "write_report"


def build_linear_graph() -> CompiledStateGraph:
    """Build a planner-search-writer comparison baseline."""

    builder = StateGraph(
        ResearchState,
        input_schema=ResearchInputState,
        output_schema=ResearchOutputState,
    )
    builder.add_node("create_brief", create_brief_node)
    builder.add_node("search", search_node)
    builder.add_node("write_report", write_report_node)
    builder.add_edge(START, "create_brief")
    builder.add_conditional_edges(
        "create_brief",
        route_after_linear_brief,
        {
            "search": "search",
            "end": END,
        },
    )
    builder.add_conditional_edges(
        "search",
        route_after_linear_search,
        {
            "write_report": "write_report",
            "end": END,
        },
    )
    builder.add_edge("write_report", END)

    return builder.compile()


linear_graph = build_linear_graph()


VARIANTS: dict[str, EvaluationVariant] = {
    "linear": EvaluationVariant(
        name="linear",
        graph=linear_graph,
        config_overrides={
            "max_tool_retries": 0,
            "max_model_retries": 0,
            "max_compression_retries": 0,
            "max_report_retries": 0,
        },
        description=(
            "Linear planner-search-writer graph without supervisor, "
            "researcher loops, or automatic retries."
        ),
    ),
    "multi_agent": EvaluationVariant(
        name="multi_agent",
        graph=research_graph,
        config_overrides={
            "max_tool_retries": 0,
            "max_model_retries": 0,
            "max_compression_retries": 0,
            "max_report_retries": 0,
        },
        description=(
            "Supervisor-researcher graph with automatic retries "
            "disabled."
        ),
    ),
    "adaptive": EvaluationVariant(
        name="adaptive",
        graph=research_graph,
        config_overrides={"research_mode": "auto", "max_tool_retries": 2,
                          "max_model_retries": 1, "max_compression_retries": 0,
                          "max_report_retries": 0},
        description="Select quick search or supervised research during planning.",
    ),
    "reliable": EvaluationVariant(
        name="reliable",
        graph=research_graph,
        config_overrides={
            "max_tool_retries": 2,
            "max_model_retries": 1,
            "max_compression_retries": 0,
            "max_report_retries": 0,
        },
        description=(
            "Complete supervisor-researcher graph with the current "
            "retry and degradation policy."
        ),
    ),
}


def get_evaluation_variant(name: str) -> EvaluationVariant:
    """Return a configured evaluation variant by name."""

    try:
        return VARIANTS[name]
    except KeyError as exc:
        raise ValueError(
            f"Unknown evaluation variant: {name!r}. "
            f"Expected one of: {', '.join(sorted(VARIANTS))}."
        ) from exc
