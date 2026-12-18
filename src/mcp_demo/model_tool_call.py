"""Let an LLM select and call an MCP tool."""

import asyncio
import sys

from pathlib import Path
from typing import Any

from dotenv import load_dotenv


SRC_DIR = Path(__file__).resolve().parents[1]
ENV_FILE = SRC_DIR.parent / ".env"
if not ENV_FILE.is_file():
    ENV_FILE = SRC_DIR / "reliable_research" / ".env"

load_dotenv(
    dotenv_path=ENV_FILE,
)


from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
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

from reliable_research.model import (
    get_researcher_model,
)


SERVER_FILE = (
    Path(__file__).resolve().parent
    / "research_server.py"
)


def print_tool_call(
    tool_call: dict[str, Any],
) -> None:
    """Print one model-generated tool call."""

    print("\nModel requested tool:")

    print(
        f"  name: "
        f"{tool_call['name']}"
    )

    print(
        f"  args: "
        f"{tool_call['args']}"
    )

    print(
        f"  id: "
        f"{tool_call['id']}"
    )


async def main() -> None:
    """Run one model-tool-model interaction."""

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

            tools: list[BaseTool] = (
                await load_mcp_tools(
                    session
                )
            )

            print("\nLoaded MCP tools:")

            for tool in tools:
                print(
                    f"- {tool.name}"
                )

            tools_by_name = {
                tool.name: tool
                for tool in tools
            }

            model = get_researcher_model()

            model_with_tools = (
                model.bind_tools(
                    tools
                )
            )

            messages = [
                SystemMessage(
                    content=(
                        "You are a research assistant. "
                        "Use the available MCP search "
                        "tool to collect evidence before "
                        "answering. Call "
                        "search_internal_sources exactly "
                        "once. After the tool result is "
                        "returned, answer concisely and "
                        "do not call another tool."
                    )
                ),
                HumanMessage(
                    content=(
                        "What do the available internal "
                        "sources say about LangGraph "
                        "reducers and checkpointing?"
                    )
                ),
            ]

            print(
                "\nCalling model with MCP "
                "tool schemas...",
                flush=True,
            )

            model_response = (
                await model_with_tools.ainvoke(
                    messages
                )
            )

            print("\nFirst model content:")
            print(model_response.content)

            tool_calls = (
                model_response.tool_calls
            )

            if not tool_calls:
                print(
                    "\nThe model did not request "
                    "a tool."
                )
                return

            tool_messages: list[
                ToolMessage
            ] = []

            for tool_call in tool_calls:
                print_tool_call(
                    tool_call
                )

                tool_name = (
                    tool_call["name"]
                )

                selected_tool = (
                    tools_by_name.get(
                        tool_name
                    )
                )

                if selected_tool is None:
                    tool_result: Any = (
                        f"Unknown tool: "
                        f"{tool_name}"
                    )

                else:
                    tool_result = (
                        await selected_tool
                        .ainvoke(
                            tool_call["args"]
                        )
                    )

                print("\nTool result:")
                print(tool_result)

                tool_messages.append(
                    ToolMessage(
                        content=tool_result,
                        name=tool_name,
                        tool_call_id=(
                            tool_call["id"]
                        ),
                    )
                )

            final_response = (
                await model_with_tools.ainvoke(
                    [
                        *messages,
                        model_response,
                        *tool_messages,
                    ]
                )
            )

            print(
                "\nFinal model response:"
            )
            print(
                final_response.content
            )

            if final_response.tool_calls:
                print(
                    "\nThe model requested "
                    "additional tools:"
                )

                for tool_call in (
                    final_response.tool_calls
                ):
                    print_tool_call(
                        tool_call
                    )


if __name__ == "__main__":
    asyncio.run(main())