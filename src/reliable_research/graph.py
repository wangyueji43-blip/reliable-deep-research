"""LangGraph workflow for reliable deep research."""

from typing import Literal
from time import time

from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt
from reliable_research.config import ResearchConfig

from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
)
from langgraph.graph import (
    END,
    START,
    StateGraph,
)

from reliable_research.nodes import (
    create_brief_node,
    search_node,
    write_report_node,
)
from reliable_research.state import (
    AgentError,
    ErrorKind,
    ResearchInputState,
    ResearchOutputState,
    ResearchState,
    RunStatus,
)
from reliable_research.supervisor import (
    supervisor_subgraph,
)


def route_after_create_brief(
    state: ResearchState,
    config: RunnableConfig | None = None,
) -> Literal[
    "review_brief",
    "search",
    "research_supervisor",
    "end",
]:
    """Route after research brief creation."""

    if (
        state.get("run_status")
        == RunStatus.FAILED
    ):
        return "end"

    if ResearchConfig.from_runnable_config(config).require_brief_approval:
        return "review_brief"
    return route_after_review(state)


def review_brief(state: ResearchState) -> dict:
    """Pause after planning so a resume does not repeat the planner call."""
    answer = interrupt({
        "type": "brief_approval",
        "message": "Approve the research brief before running searches?",
        "research_brief": state["research_brief"],
        "research_route": state.get("research_route", "deep"),
        "allowed_decisions": ["approve", "reject"],
    })
    decision = answer.get("decision") if isinstance(answer, dict) else answer
    if decision == "approve":
        return {"run_started_at_epoch": time(), "run_status": RunStatus.RUNNING}
    return {
        "run_status": RunStatus.FAILED,
        "errors": [AgentError(
            stage="review_brief", kind=ErrorKind.INVALID_INPUT,
            message="Research brief rejected.", retryable=False,
        )],
    }


def route_after_review(state: ResearchState) -> Literal["search", "research_supervisor", "end"]:
    if state.get("run_status") == RunStatus.FAILED:
        return "end"
    return "search" if state.get("research_route") == "quick" else "research_supervisor"


def route_after_search(state: ResearchState) -> Literal["write_report", "research_supervisor", "end"]:
    if state.get("run_status") == RunStatus.FAILED:
        return "end"
    if state.get("research_route") == "deep":
        return "research_supervisor"
    return "write_report"


def route_after_supervisor(
    state: ResearchState,
) -> Literal[
    "write_report",
    "end",
]:
    """Route after supervisor research."""

    research_results = state.get(
        "research_results",
        [],
    )

    sources = state.get(
        "sources",
        [],
    )

    if not research_results and not sources:
        return "end"

    return "write_report"


def build_research_graph(
    checkpointer: (
        BaseCheckpointSaver | None
    ) = None,
):
    """Build the complete research graph.

    When a checkpointer is supplied, LangGraph
    persists graph state after execution steps.
    """

    builder = StateGraph(
        ResearchState,
        input_schema=ResearchInputState,
        output_schema=ResearchOutputState,
    )

    builder.add_node(
        "create_brief",
        create_brief_node,
    )

    builder.add_node(
        "research_supervisor",
        supervisor_subgraph,
    )

    builder.add_node(
        "write_report",
        write_report_node,
    )

    builder.add_node("search", search_node)
    builder.add_conditional_edges(
        "search", route_after_search,
        {"research_supervisor": "research_supervisor", "write_report": "write_report", "end": END},
    )
    builder.add_node("review_brief", review_brief)
    builder.add_conditional_edges(
        "review_brief", route_after_review,
        {"search": "search", "research_supervisor": "research_supervisor", "end": END},
    )

    builder.add_edge(
        START,
        "create_brief",
    )

    builder.add_conditional_edges(
        "create_brief",
        route_after_create_brief,
        {
            "review_brief": "review_brief",
            "search": "search",
            "research_supervisor": (
                "research_supervisor"
            ),
            "end": END,
        },
    )

    builder.add_conditional_edges(
        "research_supervisor",
        route_after_supervisor,
        {
            "write_report": (
                "write_report"
            ),
            "end": END,
        },
    )

    builder.add_edge(
        "write_report",
        END,
    )

    return builder.compile(
        checkpointer=checkpointer,
    )


# Default graph without persistence.
#
# This preserves compatibility with existing
# scripts that import:
#
# from reliable_research.graph import research_graph
research_graph = build_research_graph()