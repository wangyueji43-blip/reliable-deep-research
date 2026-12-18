"""Run the real research graph with PostgreSQL persistence."""

import asyncio
import os

from pathlib import Path
from typing import Any

from dotenv import load_dotenv


# Load environment variables before importing
# LangGraph and the research package.
SRC_DIR = Path(__file__).resolve().parents[0]
ENV_FILE = SRC_DIR.parent / ".env"
if not ENV_FILE.is_file():
    ENV_FILE = SRC_DIR / "reliable_research" / ".env"

load_dotenv(
    dotenv_path=ENV_FILE,
)


from langchain_core.messages import (
    HumanMessage,
)
from langgraph.checkpoint.postgres.aio import (
    AsyncPostgresSaver,
)

from reliable_research.graph import (
    build_research_graph,
)
from reliable_research.state import (
    ResearchOutputState,
)


DEFAULT_THREAD_ID = (
    "persistent-research-demo-001"
)


def get_database_uri() -> str:
    """Read the PostgreSQL checkpoint URI."""

    database_uri = os.getenv(
        "CHECKPOINT_DB_URI"
    )

    if not database_uri:
        raise ValueError(
            "CHECKPOINT_DB_URI is not configured."
        )

    return database_uri


def get_thread_id() -> str:
    """Read or create the research thread ID."""

    return os.getenv(
        "RESEARCH_THREAD_ID",
        DEFAULT_THREAD_ID,
    )


def format_namespace(
    namespace: tuple[str, ...],
) -> str:
    """Format a subgraph namespace."""

    if not namespace:
        return "main"

    return " > ".join(
        part.split(":")[0]
        for part in namespace
    )


def print_node_update(
    location: str,
    node_name: str,
    update: Any,
) -> None:
    """Print one streamed node update."""

    print(
        f"\n[{location}] "
        f"completed node: {node_name}",
        flush=True,
    )

    if not isinstance(update, dict):
        return

    status = update.get(
        "run_status"
    )

    if status is not None:
        print(
            f"  status: {status}",
            flush=True,
        )

    if "research_brief" in update:
        print(
            "  research brief generated",
            flush=True,
        )

    if "search_queries" in update:
        print(
            "  planned queries: "
            f"{len(update['search_queries'])}",
            flush=True,
        )

    if "research_results" in update:
        print(
            "  research results: "
            f"{len(update['research_results'])}",
            flush=True,
        )

    if "sources" in update:
        print(
            "  returned sources: "
            f"{len(update['sources'])}",
            flush=True,
        )

    if "errors" in update:
        print(
            "  returned errors: "
            f"{len(update['errors'])}",
            flush=True,
        )

    if update.get("final_report"):
        print(
            "  final report generated",
            flush=True,
        )


async def print_root_history(
    graph,
    config: dict,
) -> None:
    """Print recent root-graph checkpoints."""

    print(
        "\n=============================="
    )
    print("Recent root checkpoints")
    print("==============================")

    checkpoint_number = 0

    async for snapshot in (
        graph.aget_state_history(
            config,
            limit=10,
        )
    ):
        checkpoint_number += 1

        checkpoint_config = (
            snapshot.config.get(
                "configurable",
                {},
            )
        )

        checkpoint_id = (
            checkpoint_config.get(
                "checkpoint_id"
            )
        )

        values = snapshot.values

        status = values.get(
            "run_status"
        )

        print(
            f"\nCheckpoint "
            f"{checkpoint_number}:"
        )
        print(
            f"  checkpoint_id: "
            f"{checkpoint_id}"
        )
        print(
            f"  next nodes: "
            f"{snapshot.next}"
        )
        print(
            f"  status: {status}"
        )


async def main() -> None:
    """Start, resume, or inspect one research thread."""

    database_uri = get_database_uri()
    thread_id = get_thread_id()

    config = {
    "configurable": {
        "thread_id": thread_id,
        "tool_timeout_seconds": 45.0,
        "model_timeout_seconds": 120.0,
        "max_tool_retries": 2,
        "max_model_retries": 1,
        "retry_base_delay_seconds": 0.5,
        "retry_max_delay_seconds": 8.0,
        "allow_partial_results": True,
    }
}

    initial_state = {
        "messages": [
            HumanMessage(
                content=(
                    "请解释 LangGraph 中 State、"
                    "Node 和 Reducer 的作用，"
                    "说明它们如何协作，并分析 "
                    "Reducer 在并行节点中的价值。"
                )
            )
        ]
    }

    print(
        "Opening PostgreSQL-backed "
        "research graph...",
        flush=True,
    )

    print(
        f"Thread ID: {thread_id}",
        flush=True,
    )

    async with (
        AsyncPostgresSaver.from_conn_string(
            database_uri
        )
    ) as checkpointer:
        await checkpointer.setup()

        graph = build_research_graph(
            checkpointer=checkpointer,
        )

        existing_snapshot = (
            await graph.aget_state(
                config
            )
        )

        should_run = True

        if not existing_snapshot.values:
            graph_input = initial_state

            print(
                "\nNo existing checkpoint found.",
                flush=True,
            )

            print(
                "Starting a new research run.",
                flush=True,
            )

        elif existing_snapshot.next:
            graph_input = None

            print(
                "\nUnfinished checkpoint found.",
                flush=True,
            )

            print(
                "Resuming from nodes:",
                existing_snapshot.next,
                flush=True,
            )

        else:
            graph_input = None
            should_run = False

            print(
                "\nThis thread has already "
                "finished.",
                flush=True,
            )

            print(
                "The persisted result will be "
                "loaded without rerunning models "
                "or tools.",
                flush=True,
            )

        if should_run:
            async for event in graph.astream(
                graph_input,
                config=config,
                stream_mode="updates",
                subgraphs=True,
                version="v2",
                durability="sync",
            ):
                if (
                    event["type"]
                    != "updates"
                ):
                    continue

                namespace = event["ns"]
                data = event["data"]

                location = format_namespace(
                    namespace
                )

                for node_name, update in (
                    data.items()
                ):
                    print_node_update(
                        location=location,
                        node_name=node_name,
                        update=update,
                    )

        snapshot = await graph.aget_state(
            config
        )

        final_output = (
            ResearchOutputState.model_validate(
                snapshot.values
            )
        )

        print(
            "\n=============================="
        )
        print("Persisted result")
        print("==============================")

        print("\nRun status:")
        print(final_output.run_status)

        if final_output.final_report:
            print("\nFinal report:")
            print(final_output.final_report)
        else:
            print(
                "\nNo final report was generated."
            )

        print(
            f"\nSources: "
            f"{len(final_output.sources)}"
        )

        print(
            f"Errors: "
            f"{len(final_output.errors)}"
        )

        print("\nLatest checkpoint:")
        print(
            f"  next nodes: "
            f"{snapshot.next}"
        )

        print(
            f"  pending interrupts: "
            f"{snapshot.interrupts}"
        )

        print(
            f"  checkpoint config: "
            f"{snapshot.config}"
        )

        await print_root_history(
            graph=graph,
            config=config,
        )

    print(
        "\nDatabase connection closed."
    )

    print(
        "The checkpoints remain in "
        "PostgreSQL."
    )


if __name__ == "__main__":
    asyncio.run(main())