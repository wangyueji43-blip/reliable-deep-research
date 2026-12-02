"""Offline tests for report-quality evaluation helpers."""

from evaluation.generate_comparison_report import load_latest_records
from evaluation.report_quality import (
    deterministic_order,
    deterministic_report_metrics,
)
from pathlib import Path


def test_deterministic_order_is_stable_and_contains_both_variants():
    first = deterministic_order("case-1", "linear", "reliable")
    second = deterministic_order("case-1", "linear", "reliable")

    assert first == second
    assert set(first) == {"linear", "reliable"}


def test_deterministic_report_metrics_validate_citation_ranges():
    path = (
        Path(__file__).parents[1]
        / "evaluation"
        / "results"
        / "linear_evaluation.jsonl"
    )
    record = next(iter(load_latest_records(path, "linear").values()))
    metrics = deterministic_report_metrics(record)

    assert metrics["report_generated"] is True
    assert metrics["citation_count"] >= metrics["valid_citation_count"]
    assert 0 <= metrics["cited_source_coverage"] <= 1
    assert 0 <= metrics["cited_text_unit_ratio"] <= 1
