"""Resume a graph from PostgreSQL."""

import os
from pathlib import Path

from dotenv import load_dotenv


SRC_DIR = Path(__file__).resolve().parents[1]
ENV_FILE = SRC_DIR.parent / ".env"
if not ENV_FILE.is_file():
    ENV_FILE = SRC_DIR / "reliable_research" / ".env"

load_dotenv(
    dotenv_path=ENV_FILE,
)


from langgraph.checkpoint.postgres import (
    PostgresSaver,
)
from langgraph.types import Command

from postgres_checkpoint_graph import (
    THREAD_ID,
    build_graph,
)


def get_database_uri() -> str:
    """Read the PostgreSQL connection URI."""

    database_uri = os.getenv(
        "CHECKPOINT_DB_URI"
    )

    if not database_uri:
        raise ValueError(
            "CHECKPOINT_DB_URI is not "
            "configured."
        )

    return database_uri


def main() -> None:
    """Resume one persisted graph thread."""

    database_uri = get_database_uri()

    config = {
        "configurable": {
            "thread_id": THREAD_ID,
        }
    }

    with PostgresSaver.from_conn_string(
        database_uri
    ) as checkpointer:
        graph = build_graph(
            checkpointer
        )

        snapshot = graph.get_state(
            config
        )

        print("\nLoaded values:")
        print(snapshot.values)

        print("\nNext nodes:")
        print(snapshot.next)

        print("\nPending interrupts:")
        print(snapshot.interrupts)

        if not snapshot.next:
            print(
                "\nThis thread has no "
                "unfinished work."
            )
            return

        if not snapshot.interrupts:
            print(
                "\nThis thread is not waiting "
                "for an approval decision."
            )
            return

        decision = input(
            "\nEnter approve or reject: "
        ).strip().lower()

        if decision not in {
            "approve",
            "reject",
        }:
            print(
                "Unsupported decision. "
                "Using reject."
            )
            decision = "reject"

        print(
            "\nResuming graph from "
            "PostgreSQL...",
            flush=True,
        )

        result = graph.invoke(
            Command(
                resume=decision
            ),
            config=config,
        )

        print("\nFinal result:")
        print(result)

        final_snapshot = graph.get_state(
            config
        )

        print("\nFinal next nodes:")
        print(final_snapshot.next)

        print("\nFinal interrupts:")
        print(final_snapshot.interrupts)

        print("\nAudit log:")

        for item in result.get(
            "audit_log",
            [],
        ):
            print(f"- {item}")


if __name__ == "__main__":
    main()