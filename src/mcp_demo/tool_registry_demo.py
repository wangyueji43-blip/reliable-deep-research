"""Discover, filter, and merge MCP and local tools."""

import asyncio
import sys

from pathlib import Path

from langchain_core.tools import (
    BaseTool,
)
from langchain_mcp_adapters.client import (
    MultiServerMCPClient,
)

from reliable_research.tools import (
    research_complete,
    think_tool,
)


SERVER_FILE = (
    Path(__file__).resolve().parent
    / "research_server.py"
)

#白名单
ALLOWED_MCP_TOOL_NAMES = {
    "search_internal_sources",
}

#必备工具检查
REQUIRED_MCP_TOOL_NAMES = {
    "search_internal_sources",
}


def create_mcp_client(
) -> MultiServerMCPClient:
    """Create the configured MCP client."""

    return MultiServerMCPClient(
        {#这里的internal_reserach
            # 它是server在client配置中的名字
            #后续也可以添加其他的配置
            #”github“ :{…}
            #postgres:{…}
            "internal_research": {
                "transport": "stdio",
                "command": sys.executable,
                "args": [
                    str(SERVER_FILE),
                ],
                "cwd": str(
                    SERVER_FILE.parent
                ),
            }
        }
    )

#白名单过滤函数
def filter_allowed_tools(
    tools: list[BaseTool],
) -> list[BaseTool]:
    """Keep only explicitly allowed MCP tools."""

    allowed_tools = [
        tool
        for tool in tools
        if tool.name
        in ALLOWED_MCP_TOOL_NAMES
    ]

    discovered_names = {
        tool.name
        for tool in tools
    }

    allowed_names = {
        tool.name
        for tool in allowed_tools
    }

    blocked_names = (
        discovered_names
        - allowed_names
    )

    if blocked_names:
        print(
            "\nBlocked MCP tools:"
        )

        for name in sorted(
            blocked_names
        ):
            print(
                f"- {name}"
            )

    missing_required_names = (
        REQUIRED_MCP_TOOL_NAMES
        - allowed_names
    )

    if missing_required_names:
        missing_text = ", ".join(
            sorted(
                missing_required_names
            )
        )

        raise ValueError(
            "Required MCP tools were not "
            f"discovered: {missing_text}"
        )

    return allowed_tools

#合并tools函数
def merge_tools(
    *tool_groups: list[BaseTool],
) -> list[BaseTool]:
    """Merge tools and reject duplicate names."""

    tools_by_name: dict[
        str,
        BaseTool,
    ] = {}

    for tool_group in tool_groups:
        for tool in tool_group:
            if (
                tool.name
                in tools_by_name
            ):
                raise ValueError(
                    "Duplicate tool name: "
                    f"{tool.name}"
                )

            tools_by_name[
                tool.name
            ] = tool

    return list(
        tools_by_name.values()
    )


async def main() -> None:
    """Build one approved tool registry."""

    client = create_mcp_client()

    discovered_mcp_tools = (
        #这里并不是没有使用load_mcp_tools()返回结果，而是这里
        #使用了MultiServerMCPClient管理多个Server配置然后
        #get_tools选择server并调用load_mcp_tools，这里是封装起来了
        await client.get_tools(
            server_name=(
                "internal_research"
            )
        )
    )

    print(
        "\nDiscovered MCP tools:"
    )

    for tool in discovered_mcp_tools:
        print(
            f"- {tool.name}"
        )

    allowed_mcp_tools = (
        filter_allowed_tools(
            discovered_mcp_tools
        )
    )

    print(
        "\nAllowed MCP tools:"
    )

    for tool in allowed_mcp_tools:
        print(
            f"- {tool.name}"
        )

    local_tools: list[BaseTool] = [
        think_tool,
        research_complete,
    ]

    all_tools = merge_tools(
        local_tools,
        allowed_mcp_tools,
    )

    print(
        "\nFinal tool registry:"
    )

    for tool in all_tools:
        print(
            f"- {tool.name} "
            f"({type(tool).__name__})"
        )

    tools_by_name = {
        tool.name: tool
        for tool in all_tools
    }

    search_tool = tools_by_name[
        "search_internal_sources"
    ]

    result = await search_tool.ainvoke(
        {
            "query": (
                "LangGraph state "
                "and checkpoint"
            ),
            "max_results": 2,
        }
    )

    print(
        "\nMCP search result:"
    )
    print(result)


if __name__ == "__main__":
    asyncio.run(main())