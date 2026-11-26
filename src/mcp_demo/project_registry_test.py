"""Inspect the cached researcher tool registry."""

import asyncio

from langchain_core.tools import (
    BaseTool,
)

from reliable_research.mcp_tools import (
    get_researcher_tools,refresh_researcher_tools
)


async def main() -> None:
    """Load researcher tools twice."""

    first_tools: list[BaseTool] = (
        await get_researcher_tools()
        # await refresh_researcher_tools()
    )

    second_tools: list[BaseTool] = (
        await get_researcher_tools()
    )

    print(
        "\nFirst tool registry:"
    )

    for tool in first_tools:
        print(
            f"- {tool.name}"
        )

    print(
        "\nSecond tool registry:"
    )

    for tool in second_tools:
        print(
            f"- {tool.name}"
        )

    same_tool_instances = all(
        first_tool is second_tool
        for first_tool, second_tool
        in zip(
            first_tools,
            second_tools,
        )
    )

    print(
        "\nSame tool instances:"
    )

    print(
        same_tool_instances
    )


if __name__ == "__main__":
    asyncio.run(main())