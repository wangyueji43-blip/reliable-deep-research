"""Local tools used by the research agent."""

from langchain_core.tools import (
    tool,
    BaseTool,
)

from reliable_research.state import Source

import os
from hashlib import sha256

import httpx



@tool
async def fake_search(
    query: str,
) -> list[Source]:
    """Return deterministic sources for local development and tests."""

    if not query.strip():
        raise ValueError(
            "Search query must not be empty."
        )

    return [
        Source(
            source_id="source-langgraph-overview",
            title="LangGraph Overview",
            url="https://example.com/langgraph-overview",
            snippet=(
                "LangGraph is a framework for building "
                "stateful, long-running agent workflows."
            ),
            provider="fake_search",
        )
    ]

def tavily_source_id(url: str) -> str:
    """Search ranks are local to one request and cannot identify a citation."""
    return "tavily-" + sha256(url.encode("utf-8")).hexdigest()[:24]


@tool
async def tavily_search(
    query: str,
) -> list[Source]:
    """Search the web using Tavily."""

    if not query.strip():
        raise ValueError(
            "Search query must not be empty."
        )

    api_key = os.getenv("TAVILY_API_KEY")

    if not api_key:
        raise ValueError(
            "TAVILY_API_KEY is not configured."
        )

    async with httpx.AsyncClient(
        timeout=30.0,
    ) as client:
        response = await client.post(
            "https://api.tavily.com/search",
            headers={
                "Authorization": (
                    f"Bearer {api_key}"
                ),
                "Content-Type": "application/json",
            },
            json={
                "query": query.strip(),
                "search_depth": "basic",#基础搜索，每次1credit
                "max_results": 3,#最多返回5条
                "topic": "general",#通用搜索
                "include_answer": False,#不让tavily额外产生答案
                "include_raw_content": False,#暂时不获取网页完整上下文
            },
        )

        response.raise_for_status()
        #为什么调用 raise_for_status()？
        # response.raise_for_status()
        # HTTP 状态正常时，它什么也不做。

        # 如果返回以下错误：
        # 401：API Key 不正确
        # 429：请求频率过高
        # 500：Tavily 服务异常
        # 它会抛出 httpx.HTTPStatusError。
    response_data = response.json()
    search_results = response_data.get(
        "results",
        [],
    )

    sources = [
        Source(
            source_id=str(result.get("id") or tavily_source_id(result["url"])),
            title=result.get(
                "title",
                "Untitled source",
            ),
            url=result["url"],
            snippet=result.get(
                "content",
                "",
            ),
            provider="tavily",
        )
        for result in search_results
    ]

    return sources

def get_search_tool() -> BaseTool:
    """Return the configured search tool."""

    provider = os.getenv(
        "SEARCH_PROVIDER",
        "fake",
    ).strip().lower()

    if provider == "fake":
        return fake_search

    if provider == "tavily":
        return tavily_search

    raise ValueError(
        f"Unsupported search provider: {provider}"
    )
#researcher tools
@tool
async def think_tool(
    reflection: str,
) -> str:
    """Record strategic reflection about the research."""

    if not reflection.strip():
        raise ValueError(
            "Reflection must not be empty."
        )

    return (
        "Reflection recorded: "
        f"{reflection.strip()}"
    )
#researcher tools
@tool
async def research_complete(
    summary: str,
) -> str:
    """Signal that the researcher has enough evidence."""

    if not summary.strip():
        raise ValueError(
            "Completion summary must not be empty."
        )

    return (
        "Research marked complete: "
        f"{summary.strip()}"
    )