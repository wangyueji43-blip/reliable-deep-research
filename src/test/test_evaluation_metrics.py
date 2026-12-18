"""Tests for deterministic evaluation metrics."""

from datetime import (
    datetime,
    timezone,
)

from evaluation.metrics import (
    calculate_objective_metrics,
    calculate_trajectory_metrics,
    evaluate_hard_gates,
)
from evaluation.schemas import (
    TraceEvent,
    TraceEventType,
)
from reliable_research.state import (
    RunStatus,
)


def test_objective_metrics_count_sources_and_citations():
    metrics = calculate_objective_metrics(
        run_status=RunStatus.PARTIAL,
        final_report=(
            "Finding one [1]. "
            "Finding two [2][2]."
        ),
        sources=[
            {
                "url": "https://example.com/a/",
            },
            {
                "url": "https://example.com/a",
            },
            {
                "url": "https://example.com/b",
            },
        ],
        errors=[
            {
                "retryable": True,
            }
        ],
        duration_seconds=12.5,
    )

    assert metrics.report_generated is True
    assert metrics.source_count == 3
    assert metrics.unique_source_count == 2
    assert metrics.duplicate_source_count == 1
    assert metrics.valid_source_url_count == 3
    assert metrics.citation_count == 3
    assert metrics.cited_source_count == 2
    assert metrics.error_count == 1
    assert metrics.retryable_error_count == 1


def test_hard_gates_reject_missing_report_and_sources():
    metrics = calculate_objective_metrics(
        run_status=RunStatus.FAILED,
        final_report=None,
        sources=[],
        errors=[],
        duration_seconds=1,
    )

    result = evaluate_hard_gates(
        metrics
    )

    assert result.passed is False
    assert len(result.issues) == 3


def test_trajectory_metrics_aggregate_events():
    timestamp = datetime.now(
        timezone.utc
    )

    events = [
        TraceEvent(
            event_type=TraceEventType.NODE,
            name="researcher_model",
            timestamp=timestamp,
            status="success",
        ),
        TraceEvent(
            event_type=TraceEventType.MODEL,
            name="researcher_model",
            timestamp=timestamp,
            status="success",
            metadata={
                "input_tokens": 100,
                "output_tokens": 20,
                "estimated_cost_usd": 0.01,
            },
        ),
        TraceEvent(
            event_type=TraceEventType.TOOL,
            name="tavily_search",
            timestamp=timestamp,
            status="error",
        ),
        TraceEvent(
            event_type=TraceEventType.RETRY,
            name="tavily_search",
            timestamp=timestamp,
            status="success",
        ),
    ]

    metrics = calculate_trajectory_metrics(
        events
    )

    assert metrics.node_execution_count == 1
    assert metrics.model_call_count == 1
    assert metrics.tool_call_count == 1
    assert metrics.retry_count == 1
    assert metrics.failed_operation_count == 1
    assert metrics.unique_tool_names == [
        "tavily_search"
    ]
    assert metrics.token_usage.total_tokens == 120
    assert (
        metrics.token_usage.estimated_cost_usd
        == 0.01
    )


def test_report_with_out_of_range_citation_fails_gate():
    metrics = calculate_objective_metrics(
        run_status=RunStatus.SUCCESS, final_report="Claim [1] and [2].",
        sources=[{"url": "https://example.org"}], errors=[], duration_seconds=1,
    )
    assert metrics.invalid_citation_count == 1
    assert not evaluate_hard_gates(metrics).passed
