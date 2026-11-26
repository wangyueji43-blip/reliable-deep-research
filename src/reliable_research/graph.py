"""LangGraph workflow for reliable deep research."""

from typing import Literal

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
    write_report_node,
)
from reliable_research.state import (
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
) -> Literal[
    "research_supervisor",
    "end",
]:
    """Route after research brief creation."""

    if (
        state.get("run_status")
        == RunStatus.FAILED
    ):
        return "end"

    return "research_supervisor"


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

    builder.add_edge(
        START,
        "create_brief",
    )

    builder.add_conditional_edges(
        "create_brief",
        route_after_create_brief,
        {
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