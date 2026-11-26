"""A minimal MCP server for research tools."""

from typing import Any

from mcp.server.fastmcp import (
    FastMCP,
)


mcp = FastMCP(
    name="reliable-research-tools",
    instructions=(
        "This server provides approved internal "
        "research sources. Use search_internal_sources "
        "to retrieve sources relevant to a query."
    ),
)
"""
FastMCP 类似于 Web 开发中的 FastAPI：
app = FastAPI()
它负责：
- MCP 初始化握手；
- JSON-RPC 消息解析；
- 工具注册；
- 输入 Schema 生成；
- 参数校验；
- 工具执行；
- 结果序列化；
- 错误响应。
"""

INTERNAL_SOURCES: list[
    dict[str, str]
] = [
    {
        "source_id": "langgraph-state",
        "title": (
            "LangGraph State documentation"
        ),
        "url": (
            "https://docs.langchain.com/"
            "oss/python/langgraph/"
            "graph-api-state"
        ),
        "snippet": (
            "State defines the shared data "
            "available to graph nodes. Nodes "
            "return partial state updates."
        ),
        "keywords": (
            "langgraph state shared data "
            "node update"
        ),
    },
    {
        "source_id": "langgraph-reducer",
        "title": (
            "LangGraph Reducer documentation"
        ),
        "url": (
            "https://docs.langchain.com/"
            "oss/python/langgraph/"
            "graph-api-state"
        ),
        "snippet": (
            "Reducers define how state updates "
            "are combined. Without a reducer, "
            "a new value normally replaces the "
            "existing value."
        ),
        "keywords": (
            "langgraph reducer annotated "
            "merge state update"
        ),
    },
    {
        "source_id": "langgraph-checkpoint",
        "title": (
            "LangGraph Persistence documentation"
        ),
        "url": (
            "https://docs.langchain.com/"
            "oss/python/langgraph/"
            "persistence"
        ),
        "snippet": (
            "Checkpointers save graph state at "
            "execution boundaries and organize "
            "state by thread identifiers."
        ),
        "keywords": (
            "langgraph checkpoint persistence "
            "thread state recovery"
        ),
    },
]

# 这个装饰器会把普通 Python 函数注册为 MCP Tool。
@mcp.tool(
    name="search_internal_sources",
    description=(
        "Search approved internal research sources "
        "using a natural-language query."
    ),
    structured_output=True,
)
def search_internal_sources(
    query: str,
    max_results: int = 3,
) -> list[dict[str, str]]:
    """Return approved sources relevant to a query."""

    normalized_query = (
        query.strip().lower()
    )

    if not normalized_query:
        raise ValueError(
            "Query must not be empty."
        )

    if max_results < 1:
        raise ValueError(
            "max_results must be at least 1."
        )

    query_terms = set(
        normalized_query.split()
    )

    scored_sources: list[
        tuple[int, dict[str, str]]
    ] = []

    for source in INTERNAL_SOURCES:
        searchable_text = " ".join(
            [
                source["title"],
                source["snippet"],
                source["keywords"],
            ]
        ).lower()

        score = sum(
            1
            for term in query_terms
            if term in searchable_text
        )

        scored_sources.append(
            (
                score,
                source,
            )
        )

    scored_sources.sort(
        key=lambda item: item[0],
        reverse=True,
    )

    results: list[
        dict[str, str]
    ] = []

    for score, source in scored_sources:
        if score == 0:
            continue

        results.append(
            {
                "source_id": (
                    source["source_id"]
                ),
                "title": source["title"],
                "url": source["url"],
                "snippet": source["snippet"],
                "provider": (
                    "internal_mcp"
                ),
            }
        )

        if len(results) >= max_results:
            break

    return results


@mcp.tool(
    name="get_internal_source",
    description=(
        "Retrieve one approved internal source "
        "by its stable source ID."
    ),
    structured_output=True,
)
def get_internal_source(
    source_id: str,
) -> dict[str, Any]:
    """Return one internal source."""

    normalized_id = (
        source_id.strip()
    )

    if not normalized_id:
        raise ValueError(
            "source_id must not be empty."
        )

    for source in INTERNAL_SOURCES:
        if (
            source["source_id"]
            == normalized_id
        ):
            return {
                "found": True,
                "source": {
                    "source_id": (
                        source["source_id"]
                    ),
                    "title": source["title"],
                    "url": source["url"],
                    "snippet": (
                        source["snippet"]
                    ),
                    "provider": (
                        "internal_mcp"
                    ),
                },
            }

    return {
        "found": False,
        "source": None,
    }


if __name__ == "__main__":
    mcp.run(
        transport="stdio"
# 表示 Server 不监听 HTTP 端口，而是通过：
# stdin  接收 MCP 请求
# stdout 返回 MCP 响应
    )