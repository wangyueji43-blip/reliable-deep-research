"""MCP tool discovery and researcher tool assembly."""

import asyncio
import os
import sys

from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.tools import (
    BaseTool,
)
from langchain_mcp_adapters.client import (
    MultiServerMCPClient,
)

from reliable_research.tools import (
    get_search_tool,
    research_complete,
    think_tool,
)


ENV_FILE = (
    Path(__file__).resolve().with_name(
        ".env"
    )
)

load_dotenv(
    dotenv_path=ENV_FILE,
)


INTERNAL_MCP_SERVER_NAME = (
    "internal_research"
)

TAVILY_MCP_SERVER_NAME = (
    "tavily_remote"
)

TAVILY_MCP_URL = (
    "https://mcp.tavily.com/mcp/"
)


INTERNAL_MCP_SERVER_FILE = (
    Path(__file__).resolve().parents[1]
    / "mcp_demo"
    / "research_server.py"
)


DEFAULT_INTERNAL_ALLOWED_TOOLS = {
    "search_internal_sources",
}

DEFAULT_INTERNAL_REQUIRED_TOOLS = {
    "search_internal_sources",
}

DEFAULT_TAVILY_ALLOWED_TOOLS = {
    "tavily_search",
}

DEFAULT_TAVILY_REQUIRED_TOOLS = {
    "tavily_search",
}


def parse_boolean_env(
    variable_name: str,
    default: bool = False,
) -> bool:
    """Parse one boolean environment variable."""

    raw_value = os.getenv(
        variable_name
    )

    if raw_value is None:
        return default

    normalized_value = (
        raw_value.strip().lower()
    )

    if normalized_value in {
        "true",
        "1",
        "yes",
        "on",
    }:
        return True

    if normalized_value in {
        "false",
        "0",
        "no",
        "off",
    }:
        return False

    raise ValueError(
        f"{variable_name} must be "
        "a boolean value."
    )


def parse_tool_names_env(
    variable_name: str,
    default: set[str],
) -> set[str]:
    """Parse a comma-separated tool-name set."""

    raw_value = os.getenv(
        variable_name
    )

    if raw_value is None:
        return set(
            default
        )

    return {
        item.strip()
        for item in raw_value.split(",")
        if item.strip()
    }


def create_mcp_client(
    internal_enabled: bool,
    tavily_enabled: bool,
) -> MultiServerMCPClient:
    """Create all enabled MCP connections."""

    connections: dict[
        str,
        Any,
    ] = {}

    if internal_enabled:
        if not (
            INTERNAL_MCP_SERVER_FILE.exists()
        ):
            raise FileNotFoundError(
                "Internal MCP server file "
                "was not found: "
                f"{INTERNAL_MCP_SERVER_FILE}"
            )

        connections[
            INTERNAL_MCP_SERVER_NAME
        ] = {
            "transport": "stdio",
            "command": sys.executable,
            "args": [
                str(
                    INTERNAL_MCP_SERVER_FILE
                ),
            ],
            "cwd": str(
                INTERNAL_MCP_SERVER_FILE.parent
            ),
        }

    if tavily_enabled:
        tavily_api_key = os.getenv(
            "TAVILY_API_KEY"
        )

        if not tavily_api_key:
            raise ValueError(
                "TAVILY_API_KEY is not "
                "configured."
            )

        connections[
            TAVILY_MCP_SERVER_NAME
        ] = {
            "transport": (
                "streamable_http"
            ),
            "url": TAVILY_MCP_URL,
            "headers": {
                "Authorization": (
                    f"Bearer "
                    f"{tavily_api_key}"
                ),
            },
            "timeout": 30.0,
            "sse_read_timeout": 60.0,
        }

    if not connections:
        raise ValueError(
            "No MCP connections are enabled."
        )

    return MultiServerMCPClient(
        connections
    )


def validate_discovered_tools(
    tools: list[BaseTool],
    server_name: str,
) -> None:
    """Reject duplicate names from one server."""

    seen_names: set[str] = set()

    for tool in tools:
        if tool.name in seen_names:
            raise ValueError(
                "Duplicate MCP tool name "
                f"discovered from "
                f"{server_name}: "
                f"{tool.name}"
            )

        seen_names.add(
            tool.name
        )


def filter_mcp_tools(
    tools: list[BaseTool],
    allowed_names: set[str],
    required_names: set[str],
    server_name: str,
) -> list[BaseTool]:
    """Apply one server's tool policy."""

    if not required_names.issubset(
        allowed_names
    ):
        invalid_required_names = (
            required_names
            - allowed_names
        )

        invalid_text = ", ".join(
            sorted(
                invalid_required_names
            )
        )

        raise ValueError(
            "Required MCP tools must also "
            f"be allowed for {server_name}. "
            f"Invalid names: {invalid_text}"
        )

    discovered_names = {
        tool.name
        for tool in tools
    }

    missing_required_names = (
        required_names
        - discovered_names
    )

    if missing_required_names:
        missing_text = ", ".join(
            sorted(
                missing_required_names
            )
        )

        raise ValueError(
            "Required MCP tools were not "
            f"discovered from {server_name}: "
            f"{missing_text}"
        )

    return [
        tool
        for tool in tools
        if tool.name in allowed_names
    ]


def merge_tools(
    *tool_groups: list[BaseTool],
) -> list[BaseTool]:
    """Merge tool groups without name collisions."""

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
                    "Duplicate tool name "
                    "during assembly: "
                    f"{tool.name}"
                )

            tools_by_name[
                tool.name
            ] = tool

    return list(
        tools_by_name.values()
    )


def get_local_researcher_tools(
) -> list[BaseTool]:
    """Return locally implemented researcher tools."""

    tavily_mcp_enabled = (
        parse_boolean_env(
            "TAVILY_MCP_ENABLED",
            default=False,
        )
    )

    local_tools: list[
        BaseTool
    ] = [
        think_tool,
        research_complete,
    ]

    # 如果没有启用外部 Tavily MCP，
    # 才加入本地搜索工具。
    #
    # 启用外部 Tavily MCP 后，不加入本地
    # tavily_search，避免同名工具冲突。
    if not tavily_mcp_enabled:
        local_search_tool = (
            get_search_tool()
        )

        local_tools.insert(
            0,
            local_search_tool,
        )

    return local_tools


async def get_approved_mcp_tools(
) -> list[BaseTool]:
    """Discover and approve all enabled MCP tools."""

    internal_enabled = (
        parse_boolean_env(
            "MCP_ENABLED",
            default=False,
        )
    )

    tavily_enabled = (
        parse_boolean_env(
            "TAVILY_MCP_ENABLED",
            default=False,
        )
    )

    if (
        not internal_enabled
        and not tavily_enabled
    ):
        return []

    client = create_mcp_client(
        internal_enabled=internal_enabled,
        tavily_enabled=tavily_enabled,
    )

    approved_tool_groups: list[
        list[BaseTool]
    ] = []

    if internal_enabled:
        internal_discovered_tools = (
            await client.get_tools(
                server_name=(
                    INTERNAL_MCP_SERVER_NAME
                )
            )
        )

        validate_discovered_tools(
            tools=internal_discovered_tools,
            server_name=(
                INTERNAL_MCP_SERVER_NAME
            ),
        )

        internal_allowed_names = (
            parse_tool_names_env(
                "MCP_ALLOWED_TOOLS",
                DEFAULT_INTERNAL_ALLOWED_TOOLS,
            )
        )

        internal_required_names = (
            parse_tool_names_env(
                "MCP_REQUIRED_TOOLS",
                DEFAULT_INTERNAL_REQUIRED_TOOLS,
            )
        )

        approved_internal_tools = (
            filter_mcp_tools(
                tools=(
                    internal_discovered_tools
                ),
                allowed_names=(
                    internal_allowed_names
                ),
                required_names=(
                    internal_required_names
                ),
                server_name=(
                    INTERNAL_MCP_SERVER_NAME
                ),
            )
        )

        approved_tool_groups.append(
            approved_internal_tools
        )

    if tavily_enabled:
        tavily_discovered_tools = (
            await client.get_tools(
                server_name=(
                    TAVILY_MCP_SERVER_NAME
                )
            )
        )

        validate_discovered_tools(
            tools=tavily_discovered_tools,
            server_name=(
                TAVILY_MCP_SERVER_NAME
            ),
        )

        tavily_allowed_names = (
            parse_tool_names_env(
                "TAVILY_MCP_ALLOWED_TOOLS",
                DEFAULT_TAVILY_ALLOWED_TOOLS,
            )
        )

        tavily_required_names = (
            parse_tool_names_env(
                "TAVILY_MCP_REQUIRED_TOOLS",
                DEFAULT_TAVILY_REQUIRED_TOOLS,
            )
        )

        approved_tavily_tools = (
            filter_mcp_tools(
                tools=(
                    tavily_discovered_tools
                ),
                allowed_names=(
                    tavily_allowed_names
                ),
                required_names=(
                    tavily_required_names
                ),
                server_name=(
                    TAVILY_MCP_SERVER_NAME
                ),
            )
        )

        approved_tool_groups.append(
            approved_tavily_tools
        )

    return merge_tools(
        *approved_tool_groups
    )


async def build_researcher_tools(
) -> list[BaseTool]:
    """Assemble local and approved MCP tools."""

    local_tools = (
        get_local_researcher_tools()
    )

    mcp_tools = (
        await get_approved_mcp_tools()
    )

    return merge_tools(
        local_tools,
        mcp_tools,
    )


class ResearcherToolRegistry:
    """Cache one approved researcher tool set."""

    def __init__(
        self,
    ) -> None:
        self._tools: (
            list[BaseTool] | None
        ) = None

        self._lock: (
            asyncio.Lock | None
        ) = None

    def _get_lock(
        self,
    ) -> asyncio.Lock:
        """Create the asynchronous lock lazily."""

        if self._lock is None:
            self._lock = (
                asyncio.Lock()
            )

        return self._lock

    async def get_tools(
        self,
    ) -> list[BaseTool]:
        """Return cached tools or build them once."""

        if self._tools is not None:
            return list(
                self._tools
            )

        lock = self._get_lock()

        async with lock:
            if self._tools is None:
                self._tools = (
                    await build_researcher_tools()
                )

            return list(
                self._tools
            )

    async def refresh(
        self,
    ) -> list[BaseTool]:
        """Reload tools from current configuration."""

        lock = self._get_lock()

        async with lock:
            refreshed_tools = (
                await build_researcher_tools()
            )

            self._tools = (
                refreshed_tools
            )

            return list(
                self._tools
            )


researcher_tool_registry = (
    ResearcherToolRegistry()
)


async def get_researcher_tools(
) -> list[BaseTool]:
    """Return the process-cached tool registry."""

    return await (
        researcher_tool_registry.get_tools()
    )


async def refresh_researcher_tools(
) -> list[BaseTool]:
    """Force MCP rediscovery and tool reload."""

    return await (
        researcher_tool_registry.refresh()
    )