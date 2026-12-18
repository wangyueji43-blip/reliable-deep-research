"""Exercise the service boundary without PostgreSQL or an LLM."""

import asyncio
from dataclasses import replace
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from api.schemas import RetryResearchTaskRequest
from reliable_research.state import ResearchState

from api.repository import ResearchTaskRecord
from api.schemas import CreateResearchTaskRequest, TaskStatus
from api.service import ResearchTaskService


def test_blank_question_rejected():
    with pytest.raises(ValidationError):
        CreateResearchTaskRequest(question="   ")


@pytest.fixture
def task():
    now = datetime.now(timezone.utc)
    return ResearchTaskRecord(
        task_id="task", thread_id="thread", idempotency_key="key",
        question="How does checkpointing work?", run_config={},
        status=TaskStatus.RUNNING, final_report=None, sources=[], errors=[],
        pending_interrupt=None, created_at=now, updated_at=now,
    )


@pytest.mark.parametrize("mode", ["read_failure", "unfinished", "empty", "lost_claim"])
def test_retry_after_claim(mode, task):
    repository = AsyncMock()
    repository.claim_for_execution.return_value = None if mode == "lost_claim" else task
    repository.get_by_id.return_value = task
    repository.mark_failed.side_effect = lambda **kw: replace(
        task, status=TaskStatus.FAILED, errors=kw["errors"]
    )
    repository.mark_finished.return_value = replace(task, status=TaskStatus.SUCCESS)
    graph = AsyncMock()
    graph.aget_state.side_effect = [
        TimeoutError("read timeout") if mode == "read_failure"
        else SimpleNamespace(next=("write_report",) if mode == "unfinished" else (),
                             interrupts=(), values={}),
        SimpleNamespace(interrupts=(), values={"run_status": "success", "final_report": "ok"}),
    ]
    service = ResearchTaskService(repository=repository, graph=graph)
    result = asyncio.run(service.run_task("task", continue_from_checkpoint=True))
    if mode == "lost_claim":
        graph.aget_state.assert_not_awaited()
        graph.ainvoke.assert_not_awaited()
        assert result.status == TaskStatus.RUNNING
    elif mode == "read_failure":
        assert result.status == TaskStatus.FAILED
        assert result.errors[0].stage == "checkpoint_read"
        graph.ainvoke.assert_not_awaited()
    else:
        assert result.status == TaskStatus.SUCCESS
        graph.ainvoke.assert_awaited_once()
        call = graph.ainvoke.await_args
        assert call.kwargs["config"]["configurable"]["thread_id"] == "thread"
        if mode == "unfinished":
            assert call.args[0] is None
        else:
            assert call.args[0]["messages"][0].content == task.question


@pytest.mark.parametrize("status", [TaskStatus.SUCCESS, TaskStatus.PARTIAL])
def test_retry_after_result_write_failure(task, status):
    """A completed checkpoint survives a transient task-table write error."""
    reports = []

    def write_report(state):
        reports.append(f"report-{len(reports) + 1}")
        return {"final_report": reports[-1], "run_status": status.value}

    builder = StateGraph(ResearchState)
    builder.add_node("write_report", write_report)
    builder.add_edge(START, "write_report")
    builder.add_edge("write_report", END)
    graph = builder.compile(checkpointer=InMemorySaver())

    repository = AsyncMock()
    repository.claim_for_execution.return_value = task
    repository.claim_for_retry.return_value = task
    failed = replace(task, status=TaskStatus.FAILED)
    repository.mark_failed.return_value = failed
    repository.get_by_id.return_value = failed
    repository.mark_finished.side_effect = [
        TimeoutError("task table write timed out"),
        replace(task, status=status, final_report="report-1"),
    ]
    service = ResearchTaskService(repository=repository, graph=graph)

    async def run_and_retry():
        first = await service.run_task(task.task_id)
        assert first.status == TaskStatus.FAILED
        return await service.retry_task(
            task_id=task.task_id, request=RetryResearchTaskRequest()
        )

    result = asyncio.run(run_and_retry())
    assert result.accepted and result.status == status
    assert reports == ["report-1"]
    error = repository.mark_failed.await_args.kwargs["errors"][0]
    assert error["stage"] == "task_result_write"
    writes = repository.mark_finished.await_args_list
    assert len(writes) == 2
    assert writes[0] == writes[1]
    assert writes[1].kwargs["status"] == status


def test_retry_restores_pending_interrupt(task):
    repository = AsyncMock()
    repository.claim_for_execution.return_value = task
    repository.mark_waiting.return_value = replace(task, status=TaskStatus.WAITING)
    graph = AsyncMock()
    graph.aget_state.return_value = SimpleNamespace(
        next=("approval",),
        interrupts=(SimpleNamespace(id="approval-1", value={"message": "Approve?"}),),
    )
    service = ResearchTaskService(repository=repository, graph=graph)
    result = asyncio.run(service.run_task(task.task_id, continue_from_checkpoint=True))
    assert result.status == TaskStatus.WAITING
    pending = repository.mark_waiting.await_args.kwargs["pending_interrupt"]
    assert pending["interrupt_id"] == "approval-1"
    graph.ainvoke.assert_not_awaited()


@pytest.mark.parametrize("settings", [
    {"max_concurrent_researchers": 5},
    {"max_tool_calls_per_round": 0},
    {"checkpoint_id": "different"},
])
def test_invalid_config_rejected_before_dispatch(settings):
    with pytest.raises(ValidationError):
        CreateResearchTaskRequest(question="test", config={"configurable": settings})
