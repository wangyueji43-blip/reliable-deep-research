"""Run one researcher subgraph."""

import asyncio

from reliable_research.researcher import (
    researcher_subgraph,
)


async def main() -> None:
    result = await researcher_subgraph.ainvoke(
        {
            "research_task": (
                "研究 LangGraph Reducer 的作用、"
                "状态合并规则和典型使用场景。"
            )
        }
    )

    print("\nRun status:")
    print(result.get("run_status"))

    print("\nCompressed research:")
    print(
        result.get(
            "compressed_research",
            "",
        )
    )

    print("\nSources:")
    for source in result.get(
        "sources",
        [],
    ):
        print(
            f"- {source.title}: {source.url}"
        )

    print("\nErrors:")
    for error in result.get(
        "errors",
        [],
    ):
        print(
            f"- [{error.stage}] "
            f"{error.kind}: "
            f"{error.message}"
        )


if __name__ == "__main__":
    asyncio.run(main())