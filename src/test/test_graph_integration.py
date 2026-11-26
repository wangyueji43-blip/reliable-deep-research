"""API-free integration tests for the main graph."""

from collections.abc import (
    Callable,
)
from typing import Any

import pytest

from langchain_core.messages import (
    HumanMessage,
)

import reliable_research.graph as graph_module

from reliable_research.state import (
    AgentError,
    ErrorKind,
    ResearchOutputState,
    RunStatus,
    Source,
)


@pytest.fixture
def anyio_backend():
    return "asyncio"


def build_graph_with_fake_nodes(
    monkeypatch: pytest.MonkeyPatch,
    create_brief: Callable[..., Any],
    supervisor: Callable[..., Any],
    write_report: Callable[..., Any],
):
    """Compile the real graph topology with fake nodes."""

    monkeypatch.setattr(
        graph_module,
        "create_brief_node",
        create_brief,
    )
    monkeypatch.setattr(
        graph_module,
        "supervisor_subgraph",
        supervisor,
    )
    monkeypatch.setattr(
        graph_module,
        "write_report_node",
        write_report,
    )

    return graph_module.build_research_graph()


def make_source() -> Source:
    return Source(
        source_id="source-001",
        title="Test source",
        url="https://example.com/source",
        snippet="Verified evidence.",
        provider="fake",
    )


@pytest.mark.anyio
async def test_main_graph_success_path(
    monkeypatch: pytest.MonkeyPatch,
):
    visited_nodes: list[str] = []
    source = make_source()

    async def create_brief(
        state: dict[str, Any],
    ) -> dict[str, Any]:
        visited_nodes.append("create_brief")
        return {
            "research_brief": "test brief",
            "search_queries": [],
            "run_status": RunStatus.RUNNING,
        }

    async def supervisor(
        state: dict[str, Any],
    ) -> dict[str, Any]:
        visited_nodes.append("supervisor")
        assert state["research_brief"] == (
            "test brief"
        )
        return {
            "research_results": [
                "verified finding"
            ],
            "sources": [source],
            "raw_notes": ["raw evidence"],
            "errors": [],
            "run_status": RunStatus.SUCCESS,
        }

    async def write_report(
        state: dict[str, Any],
    ) -> dict[str, Any]:
        visited_nodes.append("write_report")
        assert state["research_results"] == [
            "verified finding"
        ]
        return {
            "final_report": "completed report",
            "run_status": RunStatus.SUCCESS,
        }

    graph = build_graph_with_fake_nodes(
        monkeypatch=monkeypatch,
        create_brief=create_brief,
        supervisor=supervisor,
        write_report=write_report,
    )

    result = await graph.ainvoke(
        {
            "messages": [
                HumanMessage(
                    content="test question",
                )
            ]
        }
    )

    output = ResearchOutputState.model_validate(
        result
    )

    assert visited_nodes == [
        "create_brief",
        "supervisor",
        "write_report",
    ]
    assert output.run_status == RunStatus.SUCCESS
    assert output.final_report == "completed report"
    assert output.sources == [source]
    assert output.errors == []


@pytest.mark.anyio
async def test_main_graph_partial_path_writes_report(
    monkeypatch: pytest.MonkeyPatch,
):
    partial_error = AgentError(
        kind=ErrorKind.TIMEOUT,
        message="One researcher timed out.",
        stage="supervisor_tools",
        retryable=True,
    )

    async def create_brief(
        state: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "research_brief": "test brief",
            "search_queries": [],
            "run_status": RunStatus.RUNNING,
        }

    async def supervisor(
        state: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "research_results": [
                "one successful finding"
            ],
            "sources": [make_source()],
            "errors": [partial_error],
            "run_status": RunStatus.PARTIAL,
        }

    async def write_report(
        state: dict[str, Any],
    ) -> dict[str, Any]:
        assert state["run_status"] == (
            RunStatus.PARTIAL
        )
        assert state["errors"] == [
            partial_error
        ]
        return {
            "final_report": "partial report",
            "run_status": RunStatus.PARTIAL,
        }

    graph = build_graph_with_fake_nodes(
        monkeypatch=monkeypatch,
        create_brief=create_brief,
        supervisor=supervisor,
        write_report=write_report,
    )

    result = await graph.ainvoke(
        {
            "messages": [
                HumanMessage(
                    content="test question",
                )
            ]
        }
    )

    output = ResearchOutputState.model_validate(
        result
    )

    assert output.run_status == RunStatus.PARTIAL
    assert output.final_report == "partial report"
    assert output.errors == [partial_error]


@pytest.mark.anyio
async def test_main_graph_stops_when_no_evidence(
    monkeypatch: pytest.MonkeyPatch,
):
    report_was_called = False

    no_evidence_error = AgentError(
        kind=ErrorKind.INTERNAL,
        message="No evidence was produced.",
        stage="finalize_supervisor",
        retryable=False,
    )

    async def create_brief(
        state: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "research_brief": "test brief",
            "search_queries": [],
            "run_status": RunStatus.RUNNING,
        }

    async def supervisor(
        state: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "research_results": [],
            "sources": [],
            "errors": [no_evidence_error],
            "run_status": RunStatus.PARTIAL,
        }

    async def write_report(
        state: dict[str, Any],
    ) -> dict[str, Any]:
        nonlocal report_was_called
        report_was_called = True
        return {}

    graph = build_graph_with_fake_nodes(
        monkeypatch=monkeypatch,
        create_brief=create_brief,
        supervisor=supervisor,
        write_report=write_report,
    )

    result = await graph.ainvoke(
        {
            "messages": [
                HumanMessage(
                    content="test question",
                )
            ]
        }
    )

    output = ResearchOutputState.model_validate(
        result
    )

    assert report_was_called is False
    assert output.run_status == RunStatus.PARTIAL
    assert output.final_report is None
    assert output.errors == [no_evidence_error]


@pytest.mark.anyio
async def test_main_graph_stops_after_brief_failure(
    monkeypatch: pytest.MonkeyPatch,
):
    downstream_was_called = False

    input_error = AgentError(
        kind=ErrorKind.INVALID_INPUT,
        message="The user request is empty.",
        stage="create_brief",
        retryable=False,
    )

    async def create_brief(
        state: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "errors": [input_error],
            "run_status": RunStatus.FAILED,
        }

    async def downstream(
        state: dict[str, Any],
    ) -> dict[str, Any]:
        nonlocal downstream_was_called
        downstream_was_called = True
        return {}

    graph = build_graph_with_fake_nodes(
        monkeypatch=monkeypatch,
        create_brief=create_brief,
        supervisor=downstream,
        write_report=downstream,
    )

    result = await graph.ainvoke(
        {
            "messages": [
                HumanMessage(
                    content="   ",
                )
            ]
        }
    )

    output = ResearchOutputState.model_validate(
        result
    )

    assert downstream_was_called is False
    assert output.run_status == RunStatus.FAILED
    assert output.final_report is None
    assert output.errors == [input_error]
