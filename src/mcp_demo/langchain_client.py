"""Load MCP tools as LangChain BaseTool objects."""

import asyncio
import sys

from pathlib import Path

from langchain_core.tools import (
    BaseTool,
)
from langchain_mcp_adapters.tools import (
    load_mcp_tools,
)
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


async def main() -> None:
    """Convert MCP tools into LangChain tools."""

    server_parameters = (
        StdioServerParameters(
            command=sys.executable,
            args=[
                str(SERVER_FILE),
            ],
            cwd=SERVER_FILE.parent,
        )
    )

    async with stdio_client(
        server_parameters
    ) as (
        read_stream,
        write_stream,
    ):
        async with ClientSession(
            read_stream,
            write_stream,
        ) as session:
            await session.initialize()
            #await session.list_tools（）可以获取到所有的tools
            #但是不能直接通过model.bind_tools()交给模型，
            #因为langchain希望的是Base Tool
            #所以这里通过load_mcp_tools实现
            # 工具名称
            # 工具描述
            # 输入 Schema
            # 执行函数
            # 异步执行函数
            tools: list[BaseTool] = (
                await load_mcp_tools(
                    session
                )
            )

            print(
                "\nLoaded LangChain tools:"
            )

            for tool in tools:
                print(
                    f"\n- Name: {tool.name}"
                )

                print(
                    f"  Python type: "
                    f"{type(tool)}"
                )

                print(
                    f"  Is BaseTool: "
                    f"{isinstance(tool, BaseTool)}"
                )

                print(
                    f"  Description: "
                    f"{tool.description}"
                )

                if tool.args_schema:
                    print(
                        "  Input schema:"
                    )

                    print(
                        get_tool_input_schema(tool)
                    )
                    # print(
                    #     tool.args_schema
                    #     .model_json_schema()
                    # )

            tools_by_name = {
                tool.name: tool
                for tool in tools
            }

            search_tool = tools_by_name[
                "search_internal_sources"
            ]
            #await session.call_tool(
            #     name="search_internal_sources",
            #     arguments={
            #         "query": "...",
            #     },
            # )
            # 如果未转换的话，就要按照上面的写法来写
            result = await search_tool.ainvoke(
                {
                    "query": (
                        "langgraph reducer "
                        "checkpoint"
                    ),
                    "max_results": 2,
                }
            )

            print(
                "\nLangChain tool result:"
            )
            print(result)

#这个函数是解决print arg schema的报错的问题的
def get_tool_input_schema(
    tool: BaseTool,
) -> dict:
    """Return a printable tool input schema."""

    args_schema = tool.args_schema

    if args_schema is None:
        return {}

    if isinstance(
        args_schema,
        dict,
    ):
        return args_schema

    if hasattr(
        args_schema,
        "model_json_schema",
    ):
        return (
            args_schema.model_json_schema()
        )

    if hasattr(
        args_schema,
        "schema",
    ):
        return args_schema.schema()

    return {
        "schema": str(args_schema)
    }
if __name__ == "__main__":
    asyncio.run(main())