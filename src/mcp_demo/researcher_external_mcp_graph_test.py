"""Test external Tavily MCP inside the researcher graph."""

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

    if not isinstance(
        update,
        dict,
    ):
        print(
            f"  update: {update}",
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
            f"  iteration: "
            f"{iteration_count}",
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
            if not message.tool_calls:
                print(
                    "  model returned no "
                    "tool calls",
                    flush=True,
                )

            for tool_call in (
                message.tool_calls
            ):
                print(
                    "  model requested tool: "
                    f"{tool_call['name']}",
                    flush=True,
                )

                print(
                    "  tool arguments: "
                    f"{tool_call['args']}",
                    flush=True,
                )

                print(
                    "  tool call ID: "
                    f"{tool_call['id']}",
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

            content_preview = str(
                message.content
            )[:300]

            print(
                "  result preview: "
                f"{content_preview}",
                flush=True,
            )

    sources = update.get(
        "sources",
        [],
    )

    if sources:
        print(
            f"  new sources: "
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
            f"  new raw notes: "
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
    """Run a model-driven external MCP search."""

    initial_state = {
        "research_task": (
            "请研究 LangGraph Checkpointer "
            "如何实现持久化、中断恢复和 "
            "Human-in-the-loop。"
            "这是一次外部 Tavily MCP 测试，"
            "必须调用 tavily_search 搜索 "
            "LangChain 官方文档，"
            "不要调用 "
            "search_internal_sources。"
            "搜索时优先限制域名为 "
            "docs.langchain.com 和 "
            "reference.langchain.com。"
            "收集到足够证据后调用 "
            "research_complete。"
        )
    }

    final_state: (
        ResearcherOutputState | None
    ) = None

    requested_tool_names: list[
        str
    ] = []

    executed_tool_names: list[
        str
    ] = []

    print(
        "Starting external MCP researcher...",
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

                if not isinstance(
                    update,
                    dict,
                ):
                    continue

                for message in update.get(
                    "messages",
                    [],
                ):
                    if isinstance(
                        message,
                        AIMessage,
                    ):
                        requested_tool_names.extend(
                            tool_call["name"]
                            for tool_call
                            in message.tool_calls
                        )

                    elif isinstance(
                        message,
                        ToolMessage,
                    ):
                        if message.name:
                            executed_tool_names.append(
                                message.name
                            )

        elif event_type == "values":
            try:
                final_state = (
                    ResearcherOutputState
                    .model_validate(data)
                )
            except Exception:
                pass

    if final_state is None:
        raise RuntimeError(
            "The researcher returned no "
            "final state."
        )

    print(
        "\n=============================="
    )
    print("Final external MCP result")
    print("==============================")

    print("\nRequested tools:")
    print(requested_tool_names)

    print("\nExecuted tools:")
    print(executed_tool_names)

    print("\nRun status:")
    print(final_state.run_status)

    print(
        f"\nSources "
        f"({len(final_state.sources)}):"
    )

    for source in final_state.sources:
        print(
            f"\n- Provider: "
            f"{source.provider}"
        )

        print(
            f"  Title: "
            f"{source.title}"
        )

        print(
            f"  URL: "
            f"{source.url}"
        )

        print(
            f"  Snippet length: "
            f"{len(source.snippet)}"
        )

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

    tavily_sources = [
        source
        for source in final_state.sources
        if source.provider == "tavily_mcp"
    ]

    assert (
        "tavily_search"
        in requested_tool_names
    ), (
        "The model did not request "
        "tavily_search."
    )

    assert (
        "tavily_search"
        in executed_tool_names
    ), (
        "The external Tavily tool "
        "was not executed."
    )

    assert tavily_sources, (
        "No Tavily MCP sources were "
        "normalized into the state."
    )

    print(
        "\nExternal Tavily MCP graph "
        "test passed."
    )


if __name__ == "__main__":
    asyncio.run(main())