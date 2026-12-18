"""Offline tests for report-quality evaluation helpers."""

from evaluation.report_quality import (
    deterministic_order,
    deterministic_report_metrics,
)


def test_deterministic_order_is_stable_and_contains_both_variants():
    first = deterministic_order("case-1", "linear", "reliable")
    second = deterministic_order("case-1", "linear", "reliable")

    assert first == second
    assert set(first) == {"linear", "reliable"}


def test_deterministic_report_metrics_validate_citation_ranges(evaluation_record):
    evaluation_record.final_report = "A finding with a valid citation [1] and an invalid one [9]."
    metrics = deterministic_report_metrics(evaluation_record)
    assert metrics["invalid_citation_count"] == 1
    assert metrics["report_generated"] is True
    assert metrics["citation_count"] >= metrics["valid_citation_count"]
    assert 0 <= metrics["cited_source_coverage"] <= 1
    assert 0 <= metrics["cited_text_unit_ratio"] <= 1


def test_judge_sees_late_citations_with_original_numbers(evaluation_record):
    from evaluation.judge import build_judge_prompt

    source = evaluation_record.sources[0]
    evaluation_record.sources = [
        source.model_copy(update={"title": f"source-{n}"}) for n in range(1, 16)
    ]
    evaluation_record.final_report = "Finding [15]."
    prompt = build_judge_prompt(evaluation_record)
    assert "[15] source-15" in prompt
    assert "[14] source-14" not in prompt
