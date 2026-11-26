"""Demonstrate checkpoint pause and resume."""
#检查中断与恢复机制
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
    """State used by the interruption demo."""

    topic: str

    notes: Annotated[
        list[str],
        operator.add,
    ]

    step_count: int


def create_plan(
    state: DemoState,
) -> dict:
    """Create one planning note."""

    print(
        "\nExecuting create_plan...",
        flush=True,
    )

    return {
        "notes": [
            (
                "Created plan for: "
                f"{state['topic']}"
            )
        ],
        "step_count": (
            state.get("step_count", 0) + 1
        ),
    }


def collect_evidence(
    state: DemoState,
) -> dict:
    """Create one evidence note."""

    print(
        "\nExecuting collect_evidence...",
        flush=True,
    )

    return {
        "notes": [
            (
                "Collected evidence for: "
                f"{state['topic']}"
            )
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

    # Pause before this node executes.
    interrupt_before=[
        "collect_evidence",
    ],
)


def print_current_state(
    title: str,
    config: dict,
) -> None:
    """Read and print the latest checkpoint."""

    snapshot = graph.get_state(
        config
    )

    print(f"\n{title}")

    print("Values:")
    print(snapshot.values)

    print("Next:")
    print(snapshot.next)

    print("Checkpoint ID:")
    print(
        snapshot.config[
            "configurable"
        ].get(
            "checkpoint_id"
        )
    )


def main() -> None:
    """Pause and resume one graph thread."""

    config = {
        "configurable": {
            "thread_id": (
                "interrupt-demo-001"
            ),
        }
    }

    print(
        "\n=== First invocation ==="
    )

    first_result = graph.invoke(
        {
            "topic": (
                "LangGraph interruption"
            ),
            "notes": [],
            "step_count": 0,
        },
        config=config,
    )

    print("\nFirst invocation returned:")
    print(first_result)

    print_current_state(
        title=(
            "State after interruption:"
        ),
        config=config,
    )

    print(
        "\n=== Resume invocation ==="
    )

    resumed_result = graph.invoke(
        None,
        config=config,
    )

    print("\nResume invocation returned:")
    print(resumed_result)

    print_current_state(
        title="State after resume:",
        config=config,
    )


if __name__ == "__main__":
    main()