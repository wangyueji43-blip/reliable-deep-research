"""Run the complete deep research graph."""

import asyncio
from typing import Any

from langchain_core.messages import (
    HumanMessage,
)

from reliable_research.graph import (
    research_graph,
)
from reliable_research.state import (
    ResearchOutputState,
)


def format_namespace(
    namespace: tuple[str, ...],
) -> str:
    """Format a LangGraph subgraph namespace."""

    if not namespace:
        return "main"

    return " > ".join(
        part.split(":")[0]
        for part in namespace
    )


def print_node_update(
    location: str,
    node_name: str,
    update: Any,
) -> None:
    """Print a concise node update."""

    print(
        f"\n[{location}] "
        f"completed node: {node_name}",
        flush=True,
    )

    if not isinstance(update, dict):
        return

    status = update.get(
        "run_status",
    )

    if status is not None:
        print(
            f"  status: {status}",
            flush=True,
        )

    if "research_brief" in update:
        print(
            "  research brief generated",
            flush=True,
        )

    if "search_queries" in update:
        print(
            "  planned queries: "
            f"{len(update['search_queries'])}",
            flush=True,
        )

    if "research_results" in update:
        print(
            "  research results: "
            f"{len(update['research_results'])}",
            flush=True,
        )

    if "sources" in update:
        print(
            "  returned sources: "
            f"{len(update['sources'])}",
            flush=True,
        )

    if "errors" in update:
        print(
            "  returned errors: "
            f"{len(update['errors'])}",
            flush=True,
        )

    if update.get("compressed_research"):
        print(
            "  compressed research generated",
            flush=True,
        )

    if update.get("final_report"):
        print(
            "  final report generated",
            flush=True,
        )


async def main() -> None:
    """Run the complete research workflow."""

    initial_state = {
        "messages": [
            HumanMessage(
                content=(
                    "请解释 LangGraph 中 State、"
                    "Node 和 Reducer 的作用，"
                    "说明它们如何协作，并分析 "
                    "Reducer 在并行节点中的价值。"
                )
            )
        ]
    }

    final_state: (
        ResearchOutputState | None
    ) = None

    print(
        "Starting complete research graph...",
        flush=True,
    )
    config = {
    "configurable": {
        "tool_timeout_seconds": 45.0,
        "model_timeout_seconds": 120.0,
        "max_tool_retries": 2,
        "max_model_retries": 1,
        "retry_base_delay_seconds": 0.5,
        "retry_max_delay_seconds": 8.0,
        "allow_partial_results": True,
    }
}
    async for event in research_graph.astream(
        initial_state,
        config = config,
        stream_mode=[
            "updates",
            "values",
        ],
        subgraphs=True,
        version="v2",
    ):
        event_type = event["type"]
        namespace = event["ns"]
        data = event["data"]

        location = format_namespace(
            namespace
        )

        if event_type == "updates":
            for node_name, update in (
                data.items()
            ):
                print_node_update(
                    location=location,
                    node_name=node_name,
                    update=update,
                )

        elif (
            event_type == "values"
            and not namespace
        ):
            if isinstance(
                data,
                ResearchOutputState,
            ):
                final_state = data
            else:
                final_state = (
                    ResearchOutputState
                    .model_validate(data)
                )

    if final_state is None:
        print(
            "\nThe graph returned no final state."
        )
        return

    print("\n==============================")
    print("Final result")
    print("==============================")

    print("\nRun status:")
    print(final_state.run_status)

    if final_state.final_report:
        print("\nFinal report:")
        print(final_state.final_report)
    else:
        print(
            "\nNo final report was generated."
        )

    sources = final_state.sources

    print(
        f"\nSources ({len(sources)}):"
    )

    if not sources:
        print("- No sources collected.")

    for source in sources:
        print(
            f"- {source.title}: "
            f"{source.url}"
        )

    errors = final_state.errors

    print(
        f"\nErrors ({len(errors)}):"
    )

    if not errors:
        print("- No errors recorded.")

    for error in errors:
        print(
            f"- [{error.stage}] "
            f"{error.kind}: "
            f"{error.message}"
        )



if __name__ == "__main__":
    asyncio.run(main())