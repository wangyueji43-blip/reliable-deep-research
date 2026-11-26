"""Start and pause a PostgreSQL-backed graph."""

import os
from pathlib import Path

from dotenv import load_dotenv


# ENV_FILE = (
#     Path(__file__).resolve().parent
#     / "reliable_research"
#     / ".env"
# )
ENV_FILE = (
    "/wangyueji43/projects/reliable_deep_research/src/reliable_research/.env"
)
load_dotenv(
    dotenv_path=ENV_FILE,
)


from langgraph.checkpoint.postgres import (
    PostgresSaver,
)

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
    """Start one persisted graph thread."""

    database_uri = get_database_uri()

    config = {
        "configurable": {
            "thread_id": THREAD_ID,
        }
    }

    with PostgresSaver.from_conn_string(
        database_uri
    ) as checkpointer:
        # Create or migrate checkpoint tables.
        checkpointer.setup()

        graph = build_graph(
            checkpointer
        )

        print(
            "\nStarting PostgreSQL-backed "
            "graph...",
            flush=True,
        )

        result = graph.invoke(
            {
                "requested_path": (
                    "/data/research-report.md"
                ),
                "audit_log": [],
            },
            config=config,
        )

        print("\nFirst process returned:")
        print(result)

        snapshot = graph.get_state(
            config
        )

        print("\nPersisted values:")
        print(snapshot.values)

        print("\nNext nodes:")
        print(snapshot.next)

        print("\nPending interrupts:")
        print(snapshot.interrupts)

        print("\nCheckpoint config:")
        print(snapshot.config)

    print(
        "\nDatabase connection closed."
    )

    print(
        "The Python process may now exit. "
        "The checkpoint remains in PostgreSQL."
    )


if __name__ == "__main__":
    main()