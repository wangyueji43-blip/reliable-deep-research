import pytest

from reliable_research.tools import (
    fake_search,
)


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_fake_search_returns_source():
    sources = await fake_search.ainvoke({
        "query": "LangGraph State"
    })

    assert len(sources) == 1

    source = sources[0]

    assert source.source_id == (
        "source-langgraph-overview"
    )

    assert source.title == (
        "LangGraph Overview"
    )

    assert source.provider == (
        "fake_search"
    )

    assert str(source.url) == (
        "https://example.com/"
        "langgraph-overview"
    )


@pytest.mark.anyio
async def test_fake_search_rejects_empty_query():
    with pytest.raises(
        ValueError,
        match="Search query must not be empty",
    ):
        await fake_search.ainvoke({
            "query": "   "
        })


def test_fake_search_schema_contains_query():
    schema = (
        fake_search
        .args_schema
        .model_json_schema()
    )

    assert "query" in (
        schema["properties"]
    )

    assert "query" in (
        schema["required"]
    )