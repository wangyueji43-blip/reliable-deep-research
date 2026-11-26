"""Test normalization of real Tavily MCP results."""

import asyncio

from langchain_core.tools import (
    BaseTool,
)

from mcp_demo.external_tavily_test import (
    TAVILY_MCP_SERVER_NAME,
    create_tavily_mcp_client,
    load_project_environment,
)
from reliable_research.researcher import (
    normalize_source_tool_result,
)
from reliable_research.state import (
    Source,
)


async def main() -> None:
    """Call Tavily MCP and normalize its result."""

    load_project_environment()

    client = create_tavily_mcp_client()

    print(
        "Discovering Tavily MCP tools...",
        flush=True,
    )

    tools = await client.get_tools(
        server_name=TAVILY_MCP_SERVER_NAME,
    )

    tools_by_name: dict[
        str,
        BaseTool,
    ] = {
        tool.name: tool
        for tool in tools
    }

    search_tool = tools_by_name.get(
        "tavily_search"
    )

    if search_tool is None:
        raise ValueError(
            "tavily_search was not discovered."
        )

    print(
        "Calling tavily_search...",
        flush=True,
    )

    raw_result = await search_tool.ainvoke(
        {
            "query": (
                "LangGraph checkpoint "
                "persistence"
            ),
            "search_depth": "basic",
            "max_results": 3,
            "include_domains": [
                "docs.langchain.com",
                "reference.langchain.com",
            ],
            "include_raw_content": False,
        }
    )

    print(
        "\nRaw result type:"
    )
    print(
        type(raw_result)
    )

    normalized_sources = (
        normalize_source_tool_result(
            raw_result
        )
    )

    print(
        f"\nNormalized sources: "
        f"{len(normalized_sources)}"
    )

    for index, source in enumerate(
        normalized_sources,
        start=1,
    ):
        print(
            f"\n--- Source {index} ---"
        )

        print(
            f"Python type: "
            f"{type(source).__name__}"
        )

        print(
            f"Source ID: "
            f"{source.source_id}"
        )

        print(
            f"Title: "
            f"{source.title}"
        )

        print(
            f"URL: "
            f"{source.url}"
        )

        print(
            f"Provider: "
            f"{source.provider}"
        )

        print(
            f"Snippet length: "
            f"{len(source.snippet)}"
        )

        print(
            "Snippet preview:"
        )

        print(
            source.snippet[:300]
        )

    assert normalized_sources, (
        "No Source objects were produced."
    )

    assert all(
        isinstance(
            source,
            Source,
        )
        for source in normalized_sources
    ), (
        "A normalized value is not a Source."
    )

    assert all(
        source.provider == "tavily_mcp"
        for source in normalized_sources
    ), (
        "Unexpected source provider."
    )

    print(
        "\nNormalization test passed."
    )


if __name__ == "__main__":
    asyncio.run(main())