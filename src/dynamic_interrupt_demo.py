"""Demonstrate dynamic human approval."""

import operator
from typing import Annotated
from typing import Literal
from typing import TypedDict

from langgraph.checkpoint.memory import (
    InMemorySaver,
)
from langgraph.graph import (
    END,
    START,
    StateGraph,
)
from langgraph.types import (
    Command,
    interrupt,
)


class ApprovalState(
    TypedDict,
    total=False,
):
    """State used by the approval demo."""

    requested_path: str

    approval_status: str

    result: str

    audit_log: Annotated[
        list[str],
        operator.add,
    ]


def request_file_approval(
    state: ApprovalState,
) -> dict:
    """Pause and request permission."""

    requested_path = state[
        "requested_path"
    ]

    print(
        "\nEntering request_file_approval...",
        flush=True,
    )

    decision = interrupt(
        {
            "type": (
                "file_write_approval"
            ),
            "message": (
                "The agent wants to write "
                "a file. Approval is required."
            ),
            "tool_name": "write_file",
            "path": requested_path,
            "allowed_decisions": [
                "approve",
                "reject",
            ],
        }
    )

    print(
        "Received resume decision:",
        decision,
        flush=True,
    )

    if decision == "approve":
        return {
            "approval_status": (
                "approved"
            ),
            "audit_log": [
                (
                    "User approved writing "
                    f"{requested_path}."
                )
            ],
        }

    return {
        "approval_status": "rejected",
        "result": (
            "File write was rejected."
        ),
        "audit_log": [
            (
                "User rejected writing "
                f"{requested_path}."
            )
        ],
    }


def route_after_approval(
    state: ApprovalState,
) -> Literal[
    "simulate_write_file",
    "end",
]:
    """Route based on approval decision."""

    if (
        state.get("approval_status")
        == "approved"
    ):
        return "simulate_write_file"

    return "end"


def simulate_write_file(
    state: ApprovalState,
) -> dict:
    """Simulate a file write safely."""

    requested_path = state[
        "requested_path"
    ]

    print(
        "\nExecuting simulated file write...",
        flush=True,
    )

    return {
        "result": (
            "Simulated writing file: "
            f"{requested_path}"
        ),
        "audit_log": [
            (
                "Simulated file write "
                f"completed for "
                f"{requested_path}."
            )
        ],
    }


builder = StateGraph(
    ApprovalState
)

builder.add_node(
    "request_file_approval",
    request_file_approval,
)

builder.add_node(
    "simulate_write_file",
    simulate_write_file,
)

builder.add_edge(
    START,
    "request_file_approval",
)

builder.add_conditional_edges(
    "request_file_approval",
    route_after_approval,
    {
        "simulate_write_file": (
            "simulate_write_file"
        ),
        "end": END,
    },
)

builder.add_edge(
    "simulate_write_file",
    END,
)

checkpointer = InMemorySaver()

graph = builder.compile(
    checkpointer=checkpointer,
)


def main() -> None:
    """Run an interactive approval flow."""

    config = {
        "configurable": {
            "thread_id": (
                "file-approval-001"
            ),
        }
    }

    print(
        "\n=== Start file write request ==="
    )

    first_result = graph.invoke(
        {
            "requested_path": (
                "/data/research-report.md"
            ),
            "audit_log": [],
        },
        config=config,
    )

    print("\nGraph paused with:")
    print(first_result)

    snapshot = graph.get_state(
        config
    )

    print("\nState while waiting:")
    print(snapshot.values)

    print("\nNext node:")
    print(snapshot.next)

    print("\nPending interrupts:")
    print(snapshot.interrupts)
    #等待用户输入approve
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
        "\n=== Resume graph ==="
    )

    final_result = graph.invoke(
        Command(
            resume=decision
        ),
        config=config,
    )

    print("\nFinal result:")
    print(final_result)

    final_snapshot = graph.get_state(
        config
    )

    print("\nFinal next nodes:")
    print(final_snapshot.next)

    print("\nAudit log:")

    for item in final_result.get(
        "audit_log",
        [],
    ):
        print(f"- {item}")


if __name__ == "__main__":
    main()