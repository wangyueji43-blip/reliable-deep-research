"""Run the supervisor subgraph."""

import asyncio

from reliable_research.supervisor import (
    supervisor_subgraph,
)


async def main() -> None:
    initial_state = {
        "research_brief": (
            "研究 LangGraph 中 State、Node "
            "和 Reducer 的职责及协作机制。"
        )
    }

    final_state = None

    print(
        "Starting supervisor...",
        flush=True,
    )

    async for state in (
        supervisor_subgraph.astream(
            initial_state,
            stream_mode="values",
        )
    ):
        final_state = state

        iteration_count = state.get(
            "iteration_count",
            0,
        )

        result_count = len(
            state.get(
                "research_results",
                [],
            )
        )

        source_count = len(
            state.get(
                "sources",
                [],
            )
        )

        print(
            "\nSupervisor state updated:",
            flush=True,
        )
        print(
            f"- Iteration: {iteration_count}",
            flush=True,
        )
        print(
            f"- Research results: "
            f"{result_count}",
            flush=True,
        )
        print(
            f"- Sources: {source_count}",
            flush=True,
        )
        print(
            f"- Status: "
            f"{state.get('run_status')}",
            flush=True,
        )

    if final_state is None:
        print(
            "\nSupervisor returned no state."
        )
        return

    print("\nFinal status:")
    print(
        final_state.get(
            "run_status"
        )
    )

    print("\nResearch results:")

    research_results = final_state.get(
        "research_results",
        [],
    )

    if not research_results:
        print(
            "- No research results produced."
        )

    for index, result in enumerate(
        research_results,
        start=1,
    ):
        print(
            f"\n--- Researcher {index} ---"
        )
        print(result)

    print("\nUnique sources:")

    sources = final_state.get(
        "sources",
        [],
    )

    if not sources:
        print("- No sources collected.")

    for source in sources:
        print(
            f"- {source.title}: "
            f"{source.url}"
        )

    errors = final_state.get(
        "errors",
        [],
    )

    if errors:
        print("\nErrors:")

        for error in errors:
            print(
                f"- [{error.stage}] "
                f"{error.kind}: "
                f"{error.message}"
            )


if __name__ == "__main__":
    asyncio.run(main())