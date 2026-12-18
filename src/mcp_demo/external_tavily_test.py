"""Test the external Tavily remote MCP server."""

import asyncio
import os

from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.tools import (
    BaseTool,
)
from langchain_mcp_adapters.client import (
    MultiServerMCPClient,
)


PROJECT_ROOT = (
    Path(__file__).resolve().parents[1]
)

SRC_DIR = Path(__file__).resolve().parents[1]
ENV_FILE = SRC_DIR.parent / ".env"
if not ENV_FILE.is_file():
    ENV_FILE = SRC_DIR / "reliable_research" / ".env"

TAVILY_MCP_SERVER_NAME = (
    "tavily_remote"
)

TAVILY_MCP_URL = (
    "https://mcp.tavily.com/mcp/"
)


def load_project_environment() -> None:
    """Load the project environment variables."""

    if not ENV_FILE.exists():
        raise FileNotFoundError(
            f"Environment file was not found: "
            f"{ENV_FILE}"
        )

    load_dotenv(
        dotenv_path=ENV_FILE,
    )


def create_tavily_mcp_client(
) -> MultiServerMCPClient:
    """Create the external Tavily MCP client."""

    api_key = os.getenv(
        "TAVILY_API_KEY"
    )

    if not api_key:
        raise ValueError(
            "TAVILY_API_KEY is not configured."
        )

    return MultiServerMCPClient(
        {
            TAVILY_MCP_SERVER_NAME: {
                "transport": (
                    "streamable_http"
                ),
                "url": TAVILY_MCP_URL,
                "headers": {
                    "Authorization": (
                        f"Bearer {api_key}"
                    ),
                },
                "timeout": 30.0,
                "sse_read_timeout": 60.0,
            }
        }
    )


def get_tool_schema(
    tool: BaseTool,
) -> dict[str, Any]:
    """Return a JSON-compatible tool schema."""

    args_schema = tool.args_schema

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

    return {
        "schema_type": (
            type(args_schema).__name__
        ),
        "schema_value": str(
            args_schema
        ),
    }


async def main() -> None:
    """Discover and call Tavily's external MCP tool."""

    load_project_environment()

    client = create_tavily_mcp_client()

    print(
        "Connecting to Tavily Remote MCP...",
        flush=True,
    )

    tools = await client.get_tools(
        server_name=TAVILY_MCP_SERVER_NAME,
    )

    print(
        f"\nDiscovered tools: "
        f"{len(tools)}",
        flush=True,
    )

    for tool in tools:
        print(
            f"\n- Name: {tool.name}"
        )

        print(
            f"  Python type: "
            f"{type(tool).__name__}"
        )

        print(
            f"  Is BaseTool: "
            f"{isinstance(tool, BaseTool)}"
        )

        print(
            f"  Description: "
            f"{tool.description}"
        )

        print(
            "  Input schema:"
        )

        print(
            get_tool_schema(tool)
        )

    tools_by_name = {
        tool.name: tool
        for tool in tools
    }

    search_tool = tools_by_name.get(
        "tavily_search"
    )

    if search_tool is None:
        available_names = ", ".join(
            sorted(
                tools_by_name
            )
        )

        raise ValueError(
            "The Tavily MCP server did not "
            "provide tavily_search. "
            "Available tools: "
            f"{available_names}"
        )

    print(
        "\nCalling external MCP tool: "
        "tavily_search",
        flush=True,
    )

    tool_result = await search_tool.ainvoke(
        {
            "query": (
                "LangGraph checkpoint "
                "persistence official "
                "documentation"
            ),
            "search_depth": "basic",
            "max_results": 2,
        }
    )

    print(
        "\nTool result Python type:"
    )

    print(
        type(tool_result)
    )

    print(
        "\nRaw external MCP result:"
    )

    print(
        tool_result
    )


if __name__ == "__main__":
    asyncio.run(main())