"""Tests for evaluation result aggregation."""

import json

from pathlib import Path

from evaluation.generate_comparison_report import (
    load_latest_records,
    summarize_variant,
)


def test_latest_record_wins_and_summary_uses_deduplicated_cases(
    tmp_path: Path,
):
    source = (
        Path(__file__).parents[1]
        / "evaluation"
        / "results"
        / "reliable_evaluation.jsonl"
    )
    lines = [
        line
        for line in source.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    first = json.loads(lines[0])
    case_id = first["case"]["id"]
    matching = [
        line
        for line in lines
        if json.loads(line)["case"]["id"] == case_id
    ]
    fixture = tmp_path / "duplicated.jsonl"
    fixture.write_text("\n".join(matching) + "\n", encoding="utf-8")

    records = load_latest_records(fixture, "reliable")
    summary = summarize_variant(records)

    assert list(records) == [case_id]
    assert summary["case_count"] == 1
    assert summary["success_count"] == 1
