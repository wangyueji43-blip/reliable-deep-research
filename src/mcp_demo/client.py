"""Connect to the local MCP research server."""

import asyncio
import sys

from pathlib import Path

from mcp import (
    ClientSession,
    StdioServerParameters,
)
from mcp.client.stdio import (
    stdio_client,
)


SERVER_FILE = (
    Path(__file__).resolve().parent
    / "research_server.py"
)
#定位server文件，Path(_file_).resolve()，当前文件路径

async def main() -> None:
    """Discover and call MCP tools."""

    server_parameters = (
        StdioServerParameters(
            command=sys.executable,#当前python解释器
            args=[
                str(SERVER_FILE),
            ],
            cwd=SERVER_FILE.parent,#设置server子进程的工作目录
        )
    )
#启动server并建立stdio通道
    async with stdio_client(
        server_parameters
    ) as (
        read_stream,
        write_stream,
    ):#创建MCP对话
        async with ClientSession(
            read_stream,
            write_stream,
        ) as session:#初始化握手
            initialization = (
                await session.initialize()
            )

            print(
                "\nConnected MCP server:"
            )
            print(
                initialization.serverInfo
            )
            #发现工具
            tools_result = (
                await session.list_tools()
            )

            print("\nDiscovered tools:")

            for tool in tools_result.tools:
                print(
                    f"\n- Name: {tool.name}"
                )

                print(
                    f"  Description: "
                    f"{tool.description}"
                )

                print(
                    f"  Input schema: "
                    f"{tool.inputSchema}"
                )
            #调用搜索工具
            search_result = (
                await session.call_tool(
                    name=(
                        "search_internal_sources"
                    ),
                    arguments={
                        "query": (
                            "langgraph state "
                            "reducer checkpoint"
                        ),
                        "max_results": 2,
                    },
                )
            )

            print("\nSearch call failed:")
            print(search_result.isError)
            #False表示MCP tool执行成功
            print("\nSearch text content:")
            print(search_result.content)
            """
            它是 MCP 标准内容块形式。
            MCP 的 content 不只能包含文本，还可能包含：
            - TextContent；
            - ImageContent；
            - AudioContent；
            - EmbeddedResource；
            - ResourceLink。
            所以 MCP Tool 比普通的字符串返回更通用
            当前返回两条来源，所以 FastMCP 将它们转换为两个 TextContent。
            """
            print(
                "\nSearch structured content:"
            )
            print(
                search_result.structuredContent
            )
            #结构化结果，程序更适合读取
            source_result = (
                await session.call_tool(
                    name="get_internal_source",
                    arguments={
                        "source_id": (
                            "langgraph-checkpoint"
                        )
                    },
                )
            )

            print(
                "\nSource structured content:"
            )
            print(
                source_result.structuredContent
            )


if __name__ == "__main__":
    asyncio.run(main())