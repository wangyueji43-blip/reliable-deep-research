"""Tests for supervisor wall-clock budget routing."""

from time import time

import pytest

from langchain_core.messages import (
    AIMessage,
)

from reliable_research.state import (
    RunStatus,
)
from reliable_research.supervisor import (
    route_after_supervisor_tools,
    supervisor_tool_node,
)


def test_supervisor_finalizes_when_budget_is_exhausted():
    route = route_after_supervisor_tools(
        {
            "run_status": RunStatus.RUNNING,
            "budget_exhausted": True,
            "research_results": [
                "usable partial research",
            ],
        }
    )

    assert route == "finalize"


def test_supervisor_does_not_finalize_without_results():
    route = route_after_supervisor_tools(
        {
            "run_status": RunStatus.RUNNING,
            "budget_exhausted": True,
            "research_results": [],
            "iteration_count": 1,
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "think_tool",
                            "args": {
                                "reflection": "need evidence",
                            },
                            "id": "budget-test-call",
                            "type": "tool_call",
                        }
                    ],
                )
            ],
        }
    )

    assert route == "supervisor_model"


@pytest.mark.anyio
async def test_supervisor_blocks_new_research_when_budget_is_low():
    update = await supervisor_tool_node(
        {
            "run_status": RunStatus.RUNNING,
            "run_started_at_epoch": time() - 300,
            "research_results": [
                "existing usable evidence",
            ],
            "sources": [],
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "ConductResearch",
                            "args": {
                                "research_task": "more research",
                            },
                            "id": "budget-conduct-call",
                            "type": "tool_call",
                        }
                    ],
                )
            ],
        },
        config={
            "configurable": {
                "total_run_time_budget_seconds": 360,
                "minimum_remaining_seconds_for_researcher": 150,
            }
        },
    )

    assert update["budget_exhausted"] is True
    assert "research_results" not in update
    assert len(update["messages"]) == 1
    assert "not started" in update["messages"][0].content
