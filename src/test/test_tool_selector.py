import pytest

from reliable_research.tools import (
    fake_search,
    get_search_tool,
    tavily_search,
)

def test_get_search_tool_returns_fake(
    monkeypatch,
):
    monkeypatch.setenv(
        "SEARCH_PROVIDER",
        "fake",
    )

    selected_tool = get_search_tool()

    assert selected_tool is fake_search

def test_get_search_tool_returns_tavily(
    monkeypatch,
):
    monkeypatch.setenv(
        "SEARCH_PROVIDER",
        "tavily",
    )

    selected_tool = get_search_tool()

    assert selected_tool is tavily_search

def test_get_search_tool_rejects_unknown_provider(
    monkeypatch,
):
    monkeypatch.setenv(
        "SEARCH_PROVIDER",
        "unknown",
    )

    with pytest.raises(
        ValueError,
        match="Unsupported search provider",
    ):
        get_search_tool()