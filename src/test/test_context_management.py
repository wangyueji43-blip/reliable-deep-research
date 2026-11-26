"""Tests for deterministic context management."""

import pytest

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
)

from reliable_research.context_management import (
    build_balanced_text_context,
    select_task_and_latest_exchange,
)


def test_balanced_context_preserves_short_items():
    result = build_balanced_text_context(
        items=[
            "first note",
            "second note",
        ],
        max_chars=100,
    )

    assert result == (
        "first note\n\nsecond note"
    )


def test_balanced_context_shares_limited_budget():
    result = build_balanced_text_context(
        items=[
            "A" * 1000,
            "B" * 1000,
            "C" * 1000,
        ],
        max_chars=300,
    )

    counts = [
        result.count("A"),
        result.count("B"),
        result.count("C"),
    ]

    assert len(result) == 300
    assert all(count > 0 for count in counts)
    assert max(counts) - min(counts) <= 1


def test_balanced_context_filters_empty_items():
    result = build_balanced_text_context(
        items=[
            "  ",
            " useful evidence ",
            "",
        ],
        max_chars=100,
    )

    assert result == "useful evidence"


def test_balanced_context_rejects_invalid_budget():
    with pytest.raises(
        ValueError,
        match="max_chars",
    ):
        build_balanced_text_context(
            items=["evidence"],
            max_chars=0,
        )


def test_select_context_keeps_latest_tool_exchange():
    task_message = HumanMessage(
        content="research task",
    )

    old_ai_message = AIMessage(
        content="old decision",
    )

    latest_ai_message = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "search",
                "args": {
                    "query": "latest query",
                },
                "id": "call-001",
                "type": "tool_call",
            }
        ],
    )

    latest_tool_message = ToolMessage(
        content="latest evidence",
        tool_call_id="call-001",
    )

    selected = select_task_and_latest_exchange(
        [
            task_message,
            old_ai_message,
            latest_ai_message,
            latest_tool_message,
        ]
    )

    assert selected == [
        task_message,
        latest_ai_message,
        latest_tool_message,
    ]

