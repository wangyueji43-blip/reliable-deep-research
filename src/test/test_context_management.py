"""Tests for deterministic context management."""

import pytest

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
)

from reliable_research.context_management import (
    build_balanced_text_context,
    estimate_authority,
    format_evidence_context,
    select_evidence_within_budget,
    select_task_and_latest_exchange,
    source_to_evidence,
)
from reliable_research.state import (
    Evidence,
    Source,
    evidence_reducer,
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


def make_source(
    *,
    source_id: str = "source-1",
    url: str = "https://docs.langchain.com/state",
    snippet: str = "Reducer combines state updates.",
) -> Source:
    return Source(
        source_id=source_id,
        title="LangGraph State documentation",
        url=url,
        snippet=snippet,
        provider="tavily",
    )


def make_evidence(
    *,
    evidence_id: str,
    task: str,
    excerpt: str,
    relevance: float,
    authority: float = 0.8,
    source_id: str | None = None,
) -> Evidence:
    return Evidence(
        evidence_id=evidence_id,
        source_id=(
            source_id
            or f"source-{evidence_id}"
        ),
        research_task=task,
        query=task,
        excerpt=excerpt,
        relevance_score=relevance,
        authority_score=authority,
    )


def test_source_to_evidence_selects_relevant_sentence():
    source = make_source(
        snippet=(
            "Installation requires Python. "
            "Reducer combines concurrent state updates. "
            "The command line starts a development server."
        ),
    )

    evidence = source_to_evidence(
        source=source,
        research_task=(
            "How does a Reducer combine state updates?"
        ),
        query="LangGraph Reducer state updates",
        max_excerpt_chars=55,
    )

    assert "Reducer combines" in evidence.excerpt
    assert len(evidence.excerpt) <= 55
    assert evidence.relevance_score > 0


def test_authority_rules_prefer_official_docs():
    official = make_source(
        url="https://docs.langchain.com/state",
    )
    community = make_source(
        source_id="source-2",
        url="https://medium.com/example/state",
    )

    assert estimate_authority(official) > (
        estimate_authority(community)
    )


def test_evidence_reducer_keeps_stronger_duplicate():
    weaker = make_evidence(
        evidence_id="same",
        task="Reducer",
        excerpt="weak evidence",
        relevance=0.2,
    )
    stronger = weaker.model_copy(
        update={"relevance_score": 0.9}
    )

    merged = evidence_reducer(
        [weaker],
        [stronger],
    )

    assert len(merged) == 1
    assert merged[0].relevance_score == 0.9


def test_evidence_selection_preserves_task_coverage():
    evidence = [
        make_evidence(
            evidence_id="a-high",
            task="State",
            excerpt="State evidence A",
            relevance=1.0,
        ),
        make_evidence(
            evidence_id="a-second",
            task="State",
            excerpt="State evidence B",
            relevance=0.9,
        ),
        make_evidence(
            evidence_id="b-only",
            task="Reducer",
            excerpt="Reducer evidence",
            relevance=0.5,
        ),
    ]

    selected = select_evidence_within_budget(
        evidence,
        max_chars=260,
        max_items=2,
    )

    assert {item.research_task for item in selected} == {
        "State",
        "Reducer",
    }
    assert all(
        item.evidence_id != "a-second"
        for item in selected
    )


def test_formatted_evidence_uses_source_numbers():
    source = make_source()
    evidence = source_to_evidence(
        source=source,
        research_task="Reducer",
        query="Reducer",
    )

    context, selected = format_evidence_context(
        evidence=[evidence],
        sources=[source],
        max_chars=1000,
        max_sources=5,
    )

    assert selected == [evidence]
    assert "Evidence [1]" in context
    assert evidence.excerpt in context


def test_tiny_budget_preserves_text_instead_of_only_separators():
    assert build_balanced_text_context(["alpha", "beta", "gamma"], 2) == "al"


def test_shorter_evidence_keeps_task_coverage():
    items = [
        make_evidence(evidence_id="long", task="A", excerpt="x" * 500, relevance=1),
        make_evidence(evidence_id="short", task="A", excerpt="a", relevance=0.1),
        make_evidence(evidence_id="b", task="B", excerpt="b", relevance=0.9),
        make_evidence(evidence_id="c", task="B", excerpt="c", relevance=0.8),
    ]
    selected = select_evidence_within_budget(items, max_chars=180)
    assert {item.research_task for item in selected} == {"A", "B"}
