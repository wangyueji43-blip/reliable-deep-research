"""Integration tests for resilient model-facing nodes."""

from typing import Any

import pytest

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

import reliable_research.nodes as nodes
import reliable_research.researcher as researcher
import reliable_research.supervisor as supervisor

from reliable_research.state import (
    ErrorKind,
    RunStatus,
    Source,
)


@pytest.fixture
def anyio_backend():
    return "asyncio"


def make_tool_exchange(
    label: str,
) -> tuple[AIMessage, ToolMessage]:
    """Create one valid AI/tool protocol pair."""

    tool_call_id = f"call-{label}"

    ai_message = AIMessage(
        content=f"{label} decision",
        tool_calls=[
            {
                "name": "search",
                "args": {
                    "query": label,
                },
                "id": tool_call_id,
                "type": "tool_call",
            }
        ],
    )

    tool_message = ToolMessage(
        content=f"{label} evidence",
        tool_call_id=tool_call_id,
    )

    return ai_message, tool_message


class AlwaysTimeoutModel:
    """Fake model that always raises a timeout."""

    def bind(
        self,
        **kwargs: Any,
    ) -> "AlwaysTimeoutModel":
        return self

    async def ainvoke(
        self,
        messages: list[Any],
        config: dict[str, Any] | None = None,
    ) -> AIMessage:
        raise TimeoutError(
            "simulated model timeout"
        )


class CapturingToolModel:
    """Fake tool-capable model that records input."""

    def __init__(self) -> None:
        self.received_messages: list[Any] = []
        self.bound_tools: list[Any] = []

    def bind_tools(
        self,
        tools: list[Any],
    ) -> "CapturingToolModel":
        self.bound_tools = tools
        return self

    async def ainvoke(
        self,
        messages: list[Any],
        config: dict[str, Any] | None = None,
    ) -> AIMessage:
        self.received_messages = list(
            messages
        )
        return AIMessage(
            content="model decision",
        )


class CapturingReportModel:
    """Fake report model that records its prompt."""

    def __init__(self) -> None:
        self.received_messages: list[Any] = []

    def bind(
        self,
        **kwargs: Any,
    ) -> "CapturingReportModel":
        return self

    async def ainvoke(
        self,
        messages: list[Any],
        config: dict[str, Any] | None = None,
    ) -> AIMessage:
        self.received_messages = list(
            messages
        )
        return AIMessage(
            content="final report",
        )


class EmptyReportModel:
    """Fake report model that returns no usable text."""

    def bind(
        self,
        **kwargs: Any,
    ) -> "EmptyReportModel":
        return self

    async def ainvoke(
        self,
        messages: list[Any],
        config: dict[str, Any] | None = None,
    ) -> AIMessage:
        return AIMessage(content="")


@pytest.mark.anyio
async def test_compression_failure_returns_partial_fallback(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        researcher,
        "get_compression_model",
        lambda: AlwaysTimeoutModel(),
    )

    update = await (
        researcher.compress_research_node(
            {
                "research_task": "test task",
                "raw_notes": [
                    "A" * 100,
                    "B" * 100,
                    "C" * 100,
                ],
                "sources": [],
            },
            config={
                "configurable": {
                    "max_model_retries": 1,
                    "max_compression_retries": 1,
                    "retry_base_delay_seconds": 0,
                    "retry_max_delay_seconds": 0.01,
                    "max_compression_input_chars": 90,
                }
            },
        )
    )

    fallback = update[
        "compressed_research"
    ]

    assert update["run_status"] == (
        RunStatus.PARTIAL
    )
    assert len(fallback) == 90
    assert all(
        marker in fallback
        for marker in (
            "A",
            "B",
            "C",
        )
    )
    assert len(update["errors"]) == 2
    assert all(
        error.kind == ErrorKind.TIMEOUT
        for error in update["errors"]
    )


@pytest.mark.anyio
async def test_researcher_model_receives_compact_context(
    monkeypatch: pytest.MonkeyPatch,
):
    fake_model = CapturingToolModel()

    async def fake_tools() -> list[Any]:
        return []

    monkeypatch.setattr(
        researcher,
        "get_researcher_model",
        lambda: fake_model,
    )
    monkeypatch.setattr(
        researcher,
        "get_researcher_tools",
        fake_tools,
    )

    old_ai, old_tool = make_tool_exchange(
        "old"
    )
    latest_ai, latest_tool = (
        make_tool_exchange("latest")
    )

    update = await researcher.researcher_model_node(
        {
            "messages": [
                HumanMessage(
                    content="research task",
                ),
                old_ai,
                old_tool,
                latest_ai,
                latest_tool,
            ],
            "raw_notes": [
                "A" * 200,
                "B" * 200,
            ],
            "iteration_count": 1,
        },
        config={
            "configurable": {
                "max_model_retries": 0,
                "max_researcher_decision_chars": 100,
            }
        },
    )

    received = fake_model.received_messages

    assert update["run_status"] == (
        RunStatus.RUNNING
    )
    assert isinstance(received[0], SystemMessage)
    assert any(
        message is latest_ai
        for message in received
    )
    assert any(
        message is latest_tool
        for message in received
    )
    assert all(
        message is not old_ai
        and message is not old_tool
        for message in received
    )

    evidence_message = received[-1]
    evidence_text = evidence_message.content.split(
        "\n\n",
        maxsplit=1,
    )[1]

    assert len(evidence_text) == 100
    assert "A" in evidence_text
    assert "B" in evidence_text


@pytest.mark.anyio
async def test_supervisor_model_receives_compact_context(
    monkeypatch: pytest.MonkeyPatch,
):
    fake_model = CapturingToolModel()

    monkeypatch.setattr(
        supervisor,
        "get_supervisor_model",
        lambda: fake_model,
    )

    old_ai, old_tool = make_tool_exchange(
        "old"
    )
    latest_ai, latest_tool = (
        make_tool_exchange("latest")
    )

    update = await supervisor.supervisor_model_node(
        {
            "messages": [
                HumanMessage(
                    content="research brief",
                ),
                old_ai,
                old_tool,
                latest_ai,
                latest_tool,
            ],
            "research_results": [
                "A" * 300,
                "B" * 300,
            ],
            "iteration_count": 1,
        },
        config={
            "configurable": {
                "max_model_retries": 0,
                "max_supervisor_context_chars": 120,
            }
        },
    )

    received = fake_model.received_messages

    assert update["run_status"] == (
        RunStatus.RUNNING
    )
    assert any(
        message is latest_ai
        for message in received
    )
    assert any(
        message is latest_tool
        for message in received
    )
    assert all(
        message is not old_ai
        and message is not old_tool
        for message in received
    )

    context_message = received[-1]
    context_text = context_message.content.split(
        "\n\n",
        maxsplit=1,
    )[1]

    assert len(context_text) == 120
    assert "A" in context_text
    assert "B" in context_text


@pytest.mark.anyio
async def test_report_node_uses_all_research_results(
    monkeypatch: pytest.MonkeyPatch,
):
    fake_model = CapturingReportModel()

    monkeypatch.setattr(
        nodes,
        "get_report_model",
        lambda: fake_model,
    )

    update = await nodes.write_report_node(
        {
            "research_brief": "test brief",
            "research_results": [
                "A" * 300,
                "B" * 300,
                "C" * 300,
            ],
            "sources": [],
            "errors": [],
            "run_status": RunStatus.RUNNING,
        },
        config={
            "configurable": {
                "max_model_retries": 0,
                "max_final_report_context_chars": 180,
            }
        },
    )

    user_prompt = (
        fake_model.received_messages[1].content
    )

    research_context = user_prompt.split(
        "Researcher findings:\n",
        maxsplit=1,
    )[1].split(
        "\n\nAvailable sources:",
        maxsplit=1,
    )[0]

    assert update["run_status"] == (
        RunStatus.SUCCESS
    )
    assert update["final_report"] == (
        "final report"
    )
    assert len(research_context) == 180
    assert "A" in research_context
    assert "B" in research_context
    assert "C" in research_context


@pytest.mark.anyio
async def test_report_timeout_returns_evidence_fallback(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        nodes,
        "get_report_model",
        lambda: AlwaysTimeoutModel(),
    )

    update = await nodes.write_report_node(
        {
            "research_brief": "test brief",
            "research_results": [
                "usable evidence",
            ],
            "sources": [
                Source(
                    source_id="source-1",
                    title="Source one",
                    url="https://example.com/one",
                    snippet="evidence",
                    provider="test",
                )
            ],
            "errors": [],
            "run_status": RunStatus.RUNNING,
        },
        config={
            "configurable": {
                "report_timeout_seconds": 0.01,
                "max_report_retries": 0,
            }
        },
    )

    assert update["run_status"] == RunStatus.PARTIAL
    assert "usable evidence" in update["final_report"]
    assert "[1] Source one" in update["final_report"]
    assert update["errors"][0].kind == ErrorKind.TIMEOUT


@pytest.mark.anyio
async def test_empty_report_returns_evidence_fallback(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        nodes,
        "get_report_model",
        lambda: EmptyReportModel(),
    )

    update = await nodes.write_report_node(
        {
            "research_brief": "test brief",
            "research_results": ["usable evidence"],
            "sources": [
                Source(
                    source_id="source-1",
                    title="Source one",
                    url="https://example.com/one",
                    snippet="evidence",
                    provider="test",
                )
            ],
            "errors": [],
            "run_status": RunStatus.RUNNING,
        },
        config={"configurable": {}},
    )

    assert update["run_status"] == RunStatus.PARTIAL
    assert "usable evidence" in update["final_report"]
    assert update["errors"][0].kind == ErrorKind.INTERNAL
