"""Deterministic metrics for evaluation results."""

import re

from typing import (
    Any,
)
from urllib.parse import (
    urlsplit,
    urlunsplit,
)

from evaluation.schemas import (
    HardGateResult,
    ObjectiveMetrics,
    TokenUsage,
    TraceEvent,
    TraceEventType,
    TrajectoryMetrics,
)
from reliable_research.state import (
    RunStatus,
)


CITATION_PATTERN = re.compile(
    r"\[(\d+)\]"
)


def get_value(
    value: Any,
    field_name: str,
    default: Any = None,
) -> Any:
    """Read a field from a model, mapping, or object."""

    if isinstance(value, dict):
        return value.get(
            field_name,
            default,
        )

    return getattr(
        value,
        field_name,
        default,
    )


def normalize_url(
    url: str,
) -> str:
    """Normalize a URL for deterministic deduplication."""

    parsed = urlsplit(
        url.strip()
    )

    normalized_path = parsed.path

    if normalized_path not in {
        "",
        "/",
    }:
        normalized_path = (
            normalized_path.rstrip("/")
        )

    return urlunsplit(
        (
            parsed.scheme.lower(),
            parsed.netloc.lower(),
            normalized_path,
            parsed.query,
            "",
        )
    )


def is_valid_http_url(
    url: str,
) -> bool:
    """Validate URL syntax without network access."""

    parsed = urlsplit(
        url.strip()
    )

    return (
        parsed.scheme.lower()
        in {
            "http",
            "https",
        }
        and bool(parsed.netloc)
    )


def calculate_objective_metrics(
    run_status: RunStatus | str,
    final_report: str | None,
    sources: list[Any],
    errors: list[Any],
    duration_seconds: float,
) -> ObjectiveMetrics:
    """Calculate reproducible metrics from graph output."""

    report_text = (
        final_report.strip()
        if isinstance(final_report, str)
        else ""
    )

    source_urls = [
        str(
            get_value(
                source,
                "url",
                "",
            )
        )
        for source in sources
    ]

    normalized_urls = [
        normalize_url(url)
        for url in source_urls
        if url.strip()
    ]

    unique_source_count = len(
        set(normalized_urls)
    )

    citation_numbers = [
        int(match)
        for match in CITATION_PATTERN.findall(
            report_text
        )
    ]

    cited_source_numbers = {
        number
        for number in citation_numbers
        if 1 <= number <= len(sources)
    }

    retryable_error_count = sum(
        bool(
            get_value(
                error,
                "retryable",
                False,
            )
        )
        for error in errors
    )

    return ObjectiveMetrics(
        run_status=RunStatus(run_status),
        report_generated=bool(report_text),
        duration_seconds=duration_seconds,
        report_char_count=len(report_text),
        source_count=len(sources),
        unique_source_count=(
            unique_source_count
        ),
        duplicate_source_count=(
            len(normalized_urls)
            - unique_source_count
        ),
        valid_source_url_count=sum(
            is_valid_http_url(url)
            for url in source_urls
        ),
        citation_count=len(
            citation_numbers
        ),
        citation_check_failed=any(
            get_value(error, "stage", "") == "report_citations" for error in errors
        ),
        invalid_citation_count=sum(
            number < 1 or number > len(sources) for number in citation_numbers
        ),
        cited_source_count=len(
            cited_source_numbers
        ),
        error_count=len(errors),
        retryable_error_count=(
            retryable_error_count
        ),
    )


def evaluate_hard_gates(
    metrics: ObjectiveMetrics,
) -> HardGateResult:
    """Apply minimum requirements before quality scoring."""

    issues: list[str] = []

    if metrics.run_status == RunStatus.FAILED:
        issues.append(
            "The graph run failed."
        )

    if not metrics.report_generated:
        issues.append(
            "No final report was generated."
        )

    if metrics.source_count == 0:
        issues.append(
            "No research sources were collected."
        )

    if (
        metrics.valid_source_url_count
        < metrics.source_count
    ):
        issues.append(
            "One or more source URLs are invalid."
        )

    if (
        metrics.source_count > 0
        and metrics.citation_count == 0
    ):
        issues.append(
            "The report does not cite its sources."
        )

    if metrics.invalid_citation_count:
        issues.append("The report references an out-of-range source number.")

    if metrics.citation_check_failed:
        issues.append("The report failed the generation-time evidence citation check.")

    return HardGateResult(
        passed=not issues,
        issues=issues,
    )


def calculate_trajectory_metrics(
    events: list[TraceEvent],
) -> TrajectoryMetrics:
    """Aggregate normalized graph trajectory events."""

    tool_names = sorted(
        {
            event.name
            for event in events
            if event.event_type
            == TraceEventType.TOOL
        }
    )

    input_tokens = sum(
        int(
            event.metadata.get(
                "input_tokens",
                0,
            )
        )
        for event in events
    )

    output_tokens = sum(
        int(
            event.metadata.get(
                "output_tokens",
                0,
            )
        )
        for event in events
    )

    recorded_costs = [
        float(event.metadata["estimated_cost_usd"])
        for event in events
        if event.metadata.get(
            "estimated_cost_usd"
        ) is not None
    ]

    return TrajectoryMetrics(
        node_execution_count=sum(
            event.event_type
            == TraceEventType.NODE
            for event in events
        ),
        model_call_count=sum(
            event.event_type
            == TraceEventType.MODEL
            for event in events
        ),
        tool_call_count=sum(
            event.event_type
            == TraceEventType.TOOL
            for event in events
        ),
        retry_count=sum(
            event.event_type
            == TraceEventType.RETRY
            for event in events
        ),
        failed_operation_count=sum(
            event.status
            in {
                "failed",
                "error",
            }
            for event in events
        ),
        unique_tool_names=tool_names,
        token_usage=TokenUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=(
                input_tokens
                + output_tokens
            ),
            estimated_cost_usd=(
                sum(recorded_costs)
                if recorded_costs
                else None
            ),
        ),
    )
