"""Stream one researcher subgraph run."""

import asyncio

from reliable_research.researcher import (
    researcher_subgraph,
)
from reliable_research.state import (
    RunStatus,
)


async def main() -> None:
    initial_state = {
        "research_task": (
            "研究 LangGraph Reducer 的作用、"
            "状态合并规则和典型使用场景。"
        )
    }

    final_state = None

    previous_iteration = -1
    previous_source_count = -1
    previous_error_count = -1

    compression_started = False

    print(
        "Starting researcher...",
        flush=True,
    )

    async for mode, chunk in (
        researcher_subgraph.astream(
            initial_state,
            stream_mode=[
                "values",
                "messages",
            ],
        )
    ):
        if mode == "messages":
            message_chunk, metadata = chunk

            node_name = metadata.get(
                "langgraph_node",
                "",
            )

            content = message_chunk.content

            if (
                node_name == "compress_research"
                and isinstance(content, str)
                and content
            ):
                if not compression_started:
                    print(
                        "\nCompressed research:",
                        flush=True,
                    )
                    compression_started = True

                print(
                    content,
                    end="",
                    flush=True,
                )

        elif mode == "values":
            state = chunk
            final_state = state

            iteration_count = state.get(
                "iteration_count",
                0,
            )

            source_count = len(
                state.get(
                    "sources",
                    [],
                )
            )

            error_count = len(
                state.get(
                    "errors",
                    [],
                )
            )

            if (
                iteration_count
                != previous_iteration
            ):
                print(
                    "\nResearch iteration:",
                    iteration_count,
                    flush=True,
                )

                previous_iteration = (
                    iteration_count
                )

            if (
                source_count
                != previous_source_count
            ):
                print(
                    "Collected unique sources:",
                    source_count,
                    flush=True,
                )

                previous_source_count = (
                    source_count
                )

            if (
                error_count
                != previous_error_count
            ):
                if error_count > 0:
                    print(
                        "Recorded errors:",
                        error_count,
                        flush=True,
                    )

                previous_error_count = (
                    error_count
                )

    if compression_started:
        print()

    if final_state is None:
        print(
            "\nThe researcher returned no state."
        )
        return

    run_status = final_state.get(
        "run_status"
    )

    print("\nRun status:")
    print(run_status)

    compressed_research = final_state.get(
        "compressed_research",
        "",
    )

    if (
        compressed_research
        and not compression_started
    ):
        print("\nCompressed research:")
        print(compressed_research)

    print("\nSources:")

    sources = final_state.get(
        "sources",
        [],
    )

    if not sources:
        print("- No sources collected.")

    for source in sources:
        print(
            f"- {source.title}: {source.url}"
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

    if run_status == RunStatus.SUCCESS:
        print(
            "\nResearch completed successfully."
        )
    elif run_status == RunStatus.PARTIAL:
        print(
            "\nResearch completed partially."
        )
    else:
        print(
            "\nResearch did not complete."
        )


if __name__ == "__main__":
    asyncio.run(main())