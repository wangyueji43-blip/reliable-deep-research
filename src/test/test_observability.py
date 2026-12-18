"""Tests for LangSmith trace propagation helpers."""

from api import observability


class FakeRunTree:
    """Minimal RunTree substitute used by the unit test."""

    def to_headers(self) -> dict[str, str]:
        """Return deterministic distributed trace headers."""

        return {
            "langsmith-trace": "test-trace",
        }


def test_trace_headers_are_extracted(
    monkeypatch,
) -> None:
    """The active trace can cross an execution boundary."""

    monkeypatch.setattr(
        observability,
        "get_current_run_tree",
        lambda: FakeRunTree(),
    )

    assert (
        observability.get_current_trace_headers()
        == {
            "langsmith-trace": "test-trace",
        }
    )


def test_trace_headers_are_optional(
    monkeypatch,
) -> None:
    """Tracing disabled must not affect business execution."""

    monkeypatch.setattr(
        observability,
        "get_current_run_tree",
        lambda: None,
    )

    assert (
        observability.get_current_trace_headers()
        is None
    )


def test_trace_failure_does_not_block_dispatch(monkeypatch):
    def broken_trace():
        raise RuntimeError("telemetry unavailable")

    monkeypatch.setattr(observability, "get_current_run_tree", broken_trace)
    assert observability.get_current_trace_headers() is None
