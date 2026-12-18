"""Run against an optional disposable PostgreSQL instance, never the app DB."""

import asyncio
import sys
from datetime import timedelta

import httpx
import pytest
from unittest.mock import AsyncMock, Mock

from api.main import app
from reliable_research import nodes
from reliable_research.state import ResearchPlan
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph import END, START, StateGraph

from api.repository import IdempotencyConflictError, ResearchTaskRepository
from api.schemas import RetryResearchTaskRequest, TaskStatus
from api.service import ResearchTaskService
from reliable_research.state import ResearchState


def test_postgres_lifecycle(tmp_path, monkeypatch):
    pgserver = pytest.importorskip("pgserver")
    with pgserver.get_server(tmp_path / "postgres", cleanup_mode="delete") as server:
        loop = asyncio.SelectorEventLoop() if sys.platform == "win32" else asyncio.new_event_loop()
        try:
            loop.run_until_complete(exercise_tasks(server.get_uri()))
            monkeypatch.setenv("CHECKPOINT_DB_URI", server.get_uri())
            loop.run_until_complete(exercise_api(monkeypatch))
        finally:
            loop.run_until_complete(loop.shutdown_asyncgens())
            loop.close()


async def exercise_tasks(uri):
    repo = ResearchTaskRepository(uri)
    await repo.open()
    try:
        await repo.setup()
        request = dict(idempotency_key="same", question="test", run_config={})
        submissions = await asyncio.gather(*(repo.create_or_get(**request) for _ in range(10)))
        assert sum(created for _, created in submissions) == 1
        assert len({row.task_id for row, _ in submissions}) == 1
        task_id = submissions[0][0].task_id
        with pytest.raises(IdempotencyConflictError):
            await repo.create_or_get(**{**request, "question": "changed"})

        claims = await asyncio.gather(*(repo.claim_for_execution(task_id) for _ in range(10)))
        assert sum(row is not None for row in claims) == 1
        await repo.mark_waiting(task_id=task_id, pending_interrupt={"interrupt_id": "v1"})
        assert await repo.claim_for_resume(task_id=task_id, interrupt_id="old") is None
        running = await repo.claim_for_resume(task_id=task_id, interrupt_id=None)
        assert running.status == TaskStatus.RUNNING
        assert not await repo.recover_stopped_task(task_id, running.updated_at - timedelta(seconds=1))
        assert await repo.recover_stopped_task(task_id, running.updated_at)
        failed = await repo.get_by_id(task_id)
        retries = await asyncio.gather(*(
            repo.claim_for_retry(task_id, failed.updated_at) for _ in range(10)
        ))
        assert sum(row is not None for row in retries) == 1
        assert await repo.claim_for_execution(task_id) is None
        await repo.mark_failed(task_id=task_id, errors=[])
        assert await repo.claim_for_retry(task_id, failed.updated_at) is None

        calls = []

        def report(state):
            calls.append(1)
            return {"final_report": "saved report", "run_status": "success"}

        async with AsyncPostgresSaver.from_conn_string(uri) as saver:
            await saver.setup()
            builder = StateGraph(ResearchState)
            builder.add_node("report", report)
            builder.add_edge(START, "report")
            builder.add_edge("report", END)
            graph = builder.compile(checkpointer=saver)
            await graph.ainvoke(
                {"messages": [("user", "test")]},
                config={"configurable": {"thread_id": running.thread_id}},
                durability="sync",
            )
            service = ResearchTaskService(repository=repo, graph=graph)
            result = await service.retry_task(task_id=task_id, request=RetryResearchTaskRequest())
            assert result.status == TaskStatus.SUCCESS
            assert calls == [1]
            saved = await repo.mark_failed(task_id=task_id, errors=[])
            assert saved.status == TaskStatus.SUCCESS
            assert saved.final_report == "saved report"
    finally:
        await repo.close()


async def exercise_api(monkeypatch):
    planner = Mock()
    planner.with_structured_output.return_value = planner
    planner.ainvoke = AsyncMock(return_value=ResearchPlan(
        research_brief="Review this plan", search_queries=[{"query": "test", "rationale": "test"}]
    ))
    monkeypatch.setattr(nodes, "get_planner_model", lambda: planner)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        workspace = await client.get("/")
        assert workspace.status_code == 200
        assert 'id="request"' in workspace.text
        assert "SAMPLE_DATA" not in workspace.text
        body = {"question": "test", "config": {"configurable": {"require_brief_approval": True}}}
        headers = {"Idempotency-Key": "review"}
        endpoint = "/research-tasks"
        response = await client.post(endpoint, json=body, headers=headers)
        response.raise_for_status()
        path = endpoint + "/" + response.json()["task_id"]
        duplicate = await client.post(endpoint, json=body, headers=headers)
        assert duplicate.json()["reused"]
        conflict = await client.post(endpoint, json={"question": "other"}, headers=headers)
        assert conflict.status_code == 409
        waiting = (await client.get(path)).json()
        assert waiting["status"] == "waiting", waiting
        interrupt_id = waiting["pending_interrupt"]["interrupt_id"]
        stale = await client.post(path + "/resume", json={"decision": "reject", "interrupt_id": "old"})
        assert stale.status_code == 409
        response = await client.post(path + "/resume", json={"decision": "reject", "interrupt_id": interrupt_id})
        response.raise_for_status()
        final = (await client.get(path)).json()
        assert final["status"] == "failed"
        assert final["errors"][0]["stage"] == "review_brief"
        planner.ainvoke.assert_awaited_once()
