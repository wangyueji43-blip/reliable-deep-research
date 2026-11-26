"""Minimal LangGraph checkpoint demonstration."""

import operator
from typing import Annotated
from typing import TypedDict

from langgraph.checkpoint.memory import (
    InMemorySaver,
)
from langgraph.graph import (
    END,
    START,
    StateGraph,
)


class DemoState(TypedDict):
    """State used by the checkpoint demo."""

    topic: str

    notes: Annotated[
        list[str],
        operator.add,
    ]

    step_count: int


def create_plan(
    state: DemoState,
) -> dict:
    """Create one deterministic planning note."""

    topic = state["topic"]

    return {
        "notes": [
            f"Created plan for: {topic}"
        ],
        "step_count": (
            state.get("step_count", 0) + 1
        ),
    }


def collect_evidence(
    state: DemoState,
) -> dict:
    """Create one deterministic evidence note."""

    topic = state["topic"]

    return {
        "notes": [
            f"Collected evidence for: {topic}"
        ],
        "step_count": (
            state.get("step_count", 0) + 1
        ),
    }


builder = StateGraph(
    DemoState
)

builder.add_node(
    "create_plan",
    create_plan,
)

builder.add_node(
    "collect_evidence",
    collect_evidence,
)

builder.add_edge(
    START,
    "create_plan",
)

builder.add_edge(
    "create_plan",
    "collect_evidence",
)

builder.add_edge(
    "collect_evidence",
    END,
)

checkpointer = InMemorySaver()

graph = builder.compile(
    checkpointer=checkpointer,
)


def print_snapshot(
    title: str,
    snapshot,
) -> None:
    """Print selected checkpoint information."""

    print(f"\n{title}")

    print("Values:")
    print(snapshot.values)

    print("Next nodes:")
    print(snapshot.next)

    print("Checkpoint config:")
    print(snapshot.config)

    print("Created at:")
    print(snapshot.created_at)


def main() -> None:
    """Run and inspect one checkpointed thread."""

    config = {
        "configurable": {
            "thread_id": "demo-thread-001",
        }
    }

    result = graph.invoke(
        {
            "topic": (
                "LangGraph Checkpointer"
            ),
            "notes": [],
            "step_count": 0,
        },
        config=config,
    )

    print("\nFinal result:")
    print(result)

    latest_snapshot = graph.get_state(
        config
    )

    print_snapshot(
        title="Latest checkpoint:",
        snapshot=latest_snapshot,
    )

    print("\nCheckpoint history:")

    history = list(
        graph.get_state_history(
            config
        )
    )

    for index, snapshot in enumerate(
        history,
        start=1,
    ):
        print(
            f"\n--- Snapshot {index} ---"
        )
        print(
            "Step count:",
            snapshot.values.get(
                "step_count"
            ),
        )
        print(
            "Notes:",
            snapshot.values.get(
                "notes",
                [],
            ),
        )
        print(
            "Next:",
            snapshot.next,
        )


if __name__ == "__main__":
    main()

# Checkpoint config:
# {'configurable': 
#  {'thread_id': 'demo-thread-001', 
#   'checkpoint_ns': '', 
#   'checkpoint_id':
#   '1f1e7079-511e-6531-8002-94d1b5db77ff'}}
# 这里的thread_id代表这组checkpoint属于哪个执行线程
# checkpoint_ns代表空字符串表示这是根 Graph。
# 以后出现子图时，可能看到不同的命名空间，用于隔离：
# Main Graph
# Supervisor Subgraph
# Researcher Subgraph
 
# checkpoint_id
# 表示这个线程里面的具体快照
