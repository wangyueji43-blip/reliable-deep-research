"""Test MCP execution inside the researcher tool node."""

import asyncio

from langchain_core.messages import (
    AIMessage,
    ToolMessage,
)

from reliable_research.researcher import (
    researcher_tool_node,
)
from reliable_research.state import (
    Source,
)


async def main() -> None:
    """Execute one deterministic MCP tool call."""

    model_message = AIMessage(
        content="",
        tool_calls=[
            {
                "name": (
                    "search_internal_sources"
                ),
                "args": {
                    "query": (
                        "LangGraph reducer "
                        "checkpoint"
                    ),
                    "max_results": 2,
                },
                "id": (
                    "test-mcp-call-001"
                ),
                "type": "tool_call",
            }
        ],
    )

    state = {
        "messages": [
            model_message,
        ],
        "sources": [],
        "raw_notes": [],
        "errors": [],
        "iteration_count": 1,
    }

    print(
        "\nCalling researcher_tool_node...",
        flush=True,
    )

    update = (
        await researcher_tool_node(
            state
        )
    )

    print(
        "\nReturned update keys:"
    )

    print(
        list(
            update.keys()
        )
    )

    messages = update.get(
        "messages",
        [],
    )

    print(
        f"\nTool messages: "
        f"{len(messages)}"
    )

    for message in messages:
        print(
            f"\n- Type: "
            f"{type(message).__name__}"
        )

        if isinstance(
            message,
            ToolMessage,
        ):
            print(
                f"  Name: "
                f"{message.name}"
            )

            print(
                f"  Tool call ID: "
                f"{message.tool_call_id}"
            )

            print(
                f"  Content: "
                f"{message.content}"
            )

    sources = update.get(
        "sources",
        [],
    )

    print(
        f"\nNormalized sources: "
        f"{len(sources)}"
    )

    for source in sources:
        print(
            f"\n- Python type: "
            f"{type(source).__name__}"
        )

        if isinstance(
            source,
            Source,
        ):
            print(
                f"  Source ID: "
                f"{source.source_id}"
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
                f"  Provider: "
                f"{source.provider}"
            )

            print(
                f"  Snippet: "
                f"{source.snippet}"
            )

    raw_notes = update.get(
        "raw_notes",
        [],
    )

    print(
        f"\nRaw notes: "
        f"{len(raw_notes)}"
    )

    for note in raw_notes:
        print(
            f"\n{note}"
        )

    errors = update.get(
        "errors",
        [],
    )

    print(
        f"\nErrors: "
        f"{len(errors)}"
    )

    for error in errors:
        print(
            f"- {error.kind}: "
            f"{error.message}"
        )


if __name__ == "__main__":
    asyncio.run(main())