"""Run all three real graphs with deterministic model and HTTP responses."""

import asyncio
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from reliable_research import nodes, researcher, supervisor, tools
from reliable_research.graph import build_research_graph
from reliable_research.state import ResearchOutputState, ResearchPlan, RoutedResearchPlan, RunStatus, Source


def call(name, identifier, **args):
    return {"name": name, "id": identifier, "args": args}


def model_returning(response):
    model = Mock()
    model.bind.return_value = model.bind_tools.return_value = model
    model.with_structured_output.return_value = model
    model.ainvoke = AsyncMock(return_value=response)
    return model


@pytest.mark.parametrize("decision", [None, "approve", "reject"])
def test_parallel_workflow(monkeypatch, decision):
    planner = model_returning(ResearchPlan(
        research_brief="Compare alpha and beta",
        search_queries=[{"query": topic, "rationale": "comparison"} for topic in ("alpha", "beta")],
    ))
    manager = model_returning(None)
    manager.ainvoke.side_effect = [
        AIMessage(content="", tool_calls=[
            call("ConductResearch", topic, research_task=topic) for topic in ("alpha", "beta")
        ]),
        AIMessage(content="", tool_calls=[call("SupervisorComplete", "done", reason="enough")]),
    ]
    worker = model_returning(None)

    async def decide(messages, config):
        topic = next(m.content for m in messages if isinstance(m, HumanMessage))
        if any(isinstance(m, ToolMessage) for m in messages):
            return AIMessage(content="done")
        return AIMessage(content="", tool_calls=[call("tavily_search", topic, query=topic)])

    worker.ainvoke.side_effect = decide
    report = model_returning(AIMessage(content="Alpha [1], beta [2]."))
    compressor = model_returning(AIMessage(content="compressed"))
    monkeypatch.setattr(nodes, "get_planner_model", lambda: planner)
    monkeypatch.setattr(nodes, "get_report_model", lambda: report)
    monkeypatch.setattr(supervisor, "get_supervisor_model", lambda: manager)
    monkeypatch.setattr(researcher, "get_researcher_model", lambda: worker)
    monkeypatch.setattr(researcher, "get_compression_model", lambda: compressor)
    monkeypatch.setattr(researcher, "get_researcher_tools", AsyncMock(return_value=[tools.tavily_search]))
    monkeypatch.setenv("TAVILY_API_KEY", "offline")
    started = set()
    both_running = asyncio.Event()

    async def respond(self, url, *, headers, json):
        topic = json["query"]
        started.add(topic)
        if len(started) == 2:
            both_running.set()
        await asyncio.wait_for(both_running.wait(), timeout=2)
        return httpx.Response(200, request=httpx.Request("POST", url), json={"results": [{
            "title": topic, "url": f"https://example.org/{topic}", "content": f"{topic} evidence",
        }]})

    monkeypatch.setattr(httpx.AsyncClient, "post", respond)
    graph = build_research_graph(InMemorySaver())
    config = {"configurable": {"thread_id": "demo", "max_tool_retries": 0}}
    config["configurable"]["require_brief_approval"] = decision is not None

    async def execute():
        result = await graph.ainvoke({"messages": [HumanMessage(content="compare")]}, config)
        if decision is not None:
            waiting = await graph.aget_state(config)
            assert waiting.interrupts[0].value["research_brief"] == "Compare alpha and beta"
            assert not started
            result = await graph.ainvoke(Command(resume=decision), config)
        return ResearchOutputState.model_validate(result)

    output = asyncio.run(execute())
    planner.ainvoke.assert_awaited_once()
    if decision == "reject":
        assert not started
        assert output.run_status == RunStatus.FAILED
        manager.ainvoke.assert_not_awaited()
        return
    assert started == {"alpha", "beta"}
    assert output.run_status == RunStatus.SUCCESS, output.errors
    assert len({source.source_id for source in output.sources}) == 2
    prompt = report.ainvoke.await_args.args[0][-1].content
    for index, source in enumerate(output.sources, 1):
        block = prompt.split(f"Evidence [{index}]")[1].split("Evidence [")[0]
        assert f"Excerpt: {source.title} evidence" in block
    assert output.final_report == "Alpha [1], beta [2]."


def test_researcher_limits_calls_and_replies_to_every_id(monkeypatch):
    tool = Mock(name="tool")
    tool.name = "think_tool"
    tool.ainvoke = AsyncMock(return_value="ok")
    monkeypatch.setattr(researcher, "get_researcher_tools", AsyncMock(return_value=[tool]))
    message = AIMessage(content="", tool_calls=[
        call("think_tool", "first"), call("research_complete", "second")
    ])
    update = asyncio.run(researcher.researcher_tool_node(
        {"messages": [message]}, {"configurable": {"max_tool_calls_per_round": 1}}
    ))
    assert [m.tool_call_id for m in update["messages"]] == ["first", "second"]
    assert update["messages"][1].status == "error"
    assert researcher.route_after_researcher_tools(
        {"messages": [message, *update["messages"]]}
    ) == "researcher_model"
    tool.ainvoke.assert_awaited_once()


def test_invalid_delegation_is_isolated(monkeypatch):
    worker = AsyncMock(return_value={"compressed_research": "usable", "run_status": "success"})
    monkeypatch.setattr(supervisor.researcher_subgraph, "ainvoke", worker)
    message = AIMessage(content="", tool_calls=[
        call("ConductResearch", "bad"), call("ConductResearch", "good", research_task="valid"),
        call("ConductResearch", "extra", research_task="extra"),
    ])
    update = asyncio.run(supervisor.supervisor_tool_node(
        {"messages": [message]}, {"configurable": {"max_concurrent_researchers": 1}}
    ))
    assert update["research_results"] == ["usable"]
    assert {m.tool_call_id for m in update["messages"]} == {"bad", "good", "extra"}
    worker.assert_awaited_once()


@pytest.mark.parametrize("content", ["No citations", "Beyond the allowed sources [2]", "Invalid [0]"])
def test_unavailable_citation_is_flagged(monkeypatch, content):
    model = model_returning(AIMessage(content=content))
    monkeypatch.setattr(nodes, "get_report_model", lambda: model)
    sources = [
        Source(source_id=str(i), title="source", url=f"https://example.org/{i}",
               provider="test", snippet="test") for i in range(2)
    ]
    result = asyncio.run(nodes.write_report_node(
        {"research_brief": "test", "research_results": ["facts"], "sources": sources},
        {"configurable": {"max_final_sources": 1}},
    ))
    assert result["run_status"] == RunStatus.PARTIAL
    assert result["errors"][0].stage == "report_citations"
    assert result["final_report"] == content


def test_no_findings_is_not_a_partial_success():
    result = supervisor.finalize_supervisor({"research_results": [], "sources": []})
    assert result["run_status"] == RunStatus.FAILED
    assert result["errors"][0].stage == "finalize_supervisor"


def test_bad_worker_output_does_not_discard_sibling(monkeypatch):
    worker = AsyncMock(side_effect=[None, {"compressed_research": "kept", "run_status": "success"}])
    monkeypatch.setattr(supervisor.researcher_subgraph, "ainvoke", worker)
    message = AIMessage(content="", tool_calls=[
        call("ConductResearch", topic, research_task=topic) for topic in ("a", "b")
    ])
    result = asyncio.run(supervisor.supervisor_tool_node({"messages": [message]}, {}))
    assert result["research_results"] == ["kept"]
    assert len(result["errors"]) == 1
    assert len(result["messages"]) == 2


@pytest.mark.parametrize("mode,review", [("auto", True), ("quick", False)])
def test_quick_route_does_not_repeat_planning(monkeypatch, mode, review):
    planner = model_returning(RoutedResearchPlan(
        research_brief="Explain state", research_route="quick",
        search_queries=[{"query": "state", "rationale": "definition"}],
    ))
    writer = model_returning(AIMessage(content="Stored evidence [1]."))
    manager = Mock(side_effect=AssertionError("unexpected delegation"))
    monkeypatch.setattr(nodes, "get_planner_model", lambda: planner)
    monkeypatch.setattr(nodes, "get_report_model", lambda: writer)
    monkeypatch.setattr(nodes, "get_search_tool", lambda: tools.fake_search)
    monkeypatch.setattr(supervisor, "get_supervisor_model", manager)
    config = {"configurable": {
        "research_mode": mode, "require_brief_approval": review, "thread_id": "quick-test",
    }}
    graph = build_research_graph(InMemorySaver())

    async def execute():
        output = await graph.ainvoke({"messages": [HumanMessage(content="state")]}, config)
        if review:
            waiting = await graph.aget_state(config)
            assert waiting.interrupts[0].value["research_route"] == "quick"
            writer.ainvoke.assert_not_awaited()
            output = await graph.ainvoke(Command(resume="approve"), config)
        return ResearchOutputState.model_validate(output)

    result = asyncio.run(execute())
    assert result.run_status == RunStatus.SUCCESS
    assert len(result.sources) == 1
    planner.ainvoke.assert_awaited_once()
    manager.assert_not_called()


@pytest.mark.parametrize("scenario", ["empty", "unauthorized", "temporary"])
def test_auto_search_escalates_only_empty_results(monkeypatch, scenario):
    from reliable_research.graph import route_after_search

    search = Mock()
    search.name = "search"
    search.ainvoke = AsyncMock(return_value=[])
    if scenario == "unauthorized":
        response = httpx.Response(401, request=httpx.Request("GET", "https://example.org"))
        search.ainvoke.side_effect = httpx.HTTPStatusError(
            "Unauthorized", request=response.request, response=response
        )
    if scenario == "temporary":
        search.ainvoke.side_effect = [TimeoutError(), [
            Source(source_id="s", title="test", url="https://example.org", snippet="ok", provider="test")
        ]]
    monkeypatch.setattr(nodes, "get_search_tool", lambda: search)
    plan = ResearchPlan(research_brief="test", search_queries=[{"query": "q", "rationale": "r"}])
    state = {"search_queries": plan.search_queries, "research_route": "quick"}
    update = asyncio.run(nodes.search_node(state, {"configurable": {
        "research_mode": "auto", "max_tool_retries": 1, "retry_base_delay_seconds": 0.01,
    }}))
    expected = {"empty": "research_supervisor", "unauthorized": "end", "temporary": "write_report"}
    assert route_after_search({**state, **update}) == expected[scenario]
    assert search.ainvoke.await_count == (2 if scenario == "temporary" else 1)


def test_report_only_lists_sources_with_selected_evidence(monkeypatch):
    from reliable_research.context_management import source_to_evidence

    sources = [
        Source(source_id=str(i), title=f"Title {i}", url=f"https://example.org/{i}",
               provider="test", snippet="A relevant excerpt.") for i in (1, 2)
    ]
    evidence = source_to_evidence(source=sources[1], research_task="test", query="test")
    writer = model_returning(AIMessage(content="A finding [2]."))
    monkeypatch.setattr(nodes, "get_report_model", lambda: writer)
    result = asyncio.run(nodes.write_report_node(
        {"research_brief": "test", "sources": sources, "evidence": [evidence]}, {}
    ))
    prompt = writer.ainvoke.await_args.args[0][-1].content
    assert "[1] Title 1" not in prompt
    assert "[2] Title 2" in prompt
    assert result["run_status"] == RunStatus.SUCCESS


def test_quick_search_enforces_query_budget(monkeypatch):
    search = Mock()
    search.name = "search"
    search.ainvoke = AsyncMock(return_value=[])
    monkeypatch.setattr(nodes, "get_search_tool", lambda: search)
    plan = ResearchPlan(
        research_brief="bounded",
        search_queries=[{"query": str(i), "rationale": "test"} for i in range(5)],
    )
    result = asyncio.run(nodes.search_node(
        {"research_route": "quick", "search_queries": plan.search_queries},
        {"configurable": {"research_mode": "auto"}},
    ))
    assert search.ainvoke.await_count == 2
    assert result["research_route"] == "deep"
