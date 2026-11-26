"""Run the complete researcher graph with MCP tools."""

import asyncio
from typing import Any

from langchain_core.messages import (
    AIMessage,
    ToolMessage,
)

from reliable_research.researcher import (
    researcher_subgraph,
)
from reliable_research.state import (
    ResearcherOutputState,
)


def print_node_update(
    node_name: str,
    update: Any,
) -> None:
    """Print one researcher node update."""

    print(
        f"\nCompleted node: {node_name}",
        flush=True,
    )

    if not isinstance(update, dict):
        print(
            f"Update: {update}",
            flush=True,
        )
        return

    run_status = update.get(
        "run_status"
    )

    if run_status is not None:
        print(
            f"  status: {run_status}",
            flush=True,
        )

    iteration_count = update.get(
        "iteration_count"
    )

    if iteration_count is not None:
        print(
            f"  iteration: {iteration_count}",
            flush=True,
        )

    messages = update.get(
        "messages",
        [],
    )

    for message in messages:
        if isinstance(
            message,
            AIMessage,
        ):
            if message.tool_calls:
                tool_names = [
                    tool_call["name"]
                    for tool_call
                    in message.tool_calls
                ]

                print(
                    "  model requested tools: "
                    f"{tool_names}",
                    flush=True,
                )
            else:
                print(
                    "  model returned no "
                    "tool calls",
                    flush=True,
                )

                if message.content:
                    print(
                        "  model content: "
                        f"{message.content}",
                        flush=True,
                    )

        elif isinstance(
            message,
            ToolMessage,
        ):
            print(
                "  executed tool: "
                f"{message.name}",
                flush=True,
            )

            print(
                "  tool call ID: "
                f"{message.tool_call_id}",
                flush=True,
            )

    sources = update.get(
        "sources",
        [],
    )

    if sources:
        print(
            f"  returned sources: "
            f"{len(sources)}",
            flush=True,
        )

        for source in sources:
            print(
                f"    - [{source.provider}] "
                f"{source.title}",
                flush=True,
            )

    raw_notes = update.get(
        "raw_notes",
        [],
    )

    if raw_notes:
        print(
            f"  returned raw notes: "
            f"{len(raw_notes)}",
            flush=True,
        )

    compressed_research = update.get(
        "compressed_research"
    )

    if compressed_research:
        print(
            "  compressed research generated",
            flush=True,
        )

    errors = update.get(
        "errors",
        [],
    )

    for error in errors:
        print(
            "  error: "
            f"[{error.stage}] "
            f"{error.kind}: "
            f"{error.message}",
            flush=True,
        )


async def main() -> None:
    """Run a real model-driven MCP research task."""

    initial_state = {
        "research_task": (
            "这是一次内部知识库工具测试。"
            "请研究 LangGraph 中 Reducer 和 "
            "Checkpoint 的作用。"
            "你必须首先调用 "
            "search_internal_sources，"
            "不要调用 tavily_search。"
            "获取足够证据后调用 "
            "research_complete。"
        )
    }

    final_state: (
        ResearcherOutputState | None
    ) = None

    print(
        "Starting model-driven MCP researcher...",
        flush=True,
    )

    async for event in (
        researcher_subgraph.astream(
            initial_state,
            stream_mode=[
                "updates",
                "values",
            ],
            version="v2",
        )
    ):
        event_type = event["type"]
        data = event["data"]

        if event_type == "updates":
            for node_name, update in (
                data.items()
            ):
                print_node_update(
                    node_name=node_name,
                    update=update,
                )

        elif event_type == "values":
            try:
                final_state = (
                    ResearcherOutputState
                    .model_validate(data)
                )
            except Exception:
                # 中间 values 事件仍可能是
                # ResearcherState，尚不满足最终
                # ResearcherOutputState。
                pass

    if final_state is None:
        print(
            "\nNo final researcher state "
            "was returned."
        )
        return

    print(
        "\n=============================="
    )
    print("Final researcher result")
    print("==============================")

    print("\nRun status:")
    print(final_state.run_status)

    print(
        f"\nSources "
        f"({len(final_state.sources)}):"
    )

    if not final_state.sources:
        print("- No sources collected.")

    for source in final_state.sources:
        print(
            f"- Provider: {source.provider}"
        )
        print(
            f"  Title: {source.title}"
        )
        print(
            f"  URL: {source.url}"
        )

    print(
        f"\nRaw notes "
        f"({len(final_state.raw_notes)}):"
    )

    for index, note in enumerate(
        final_state.raw_notes,
        start=1,
    ):
        print(
            f"\n--- Note {index} ---"
        )
        print(note)

    print("\nCompressed research:")

    if final_state.compressed_research:
        print(
            final_state.compressed_research
        )
    else:
        print(
            "No compressed research generated."
        )

    print(
        f"\nErrors "
        f"({len(final_state.errors)}):"
    )

    if not final_state.errors:
        print("- No errors.")

    for error in final_state.errors:
        print(
            f"- [{error.stage}] "
            f"{error.kind}: "
            f"{error.message}"
        )


if __name__ == "__main__":
    asyncio.run(main())