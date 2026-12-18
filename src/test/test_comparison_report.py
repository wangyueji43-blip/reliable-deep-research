"""Tests for evaluation result aggregation."""

from pathlib import Path

from evaluation.generate_comparison_report import (
    load_latest_records,
    summarize_variant,
)


def test_latest_record_wins_and_summary_uses_deduplicated_cases(
    tmp_path: Path, evaluation_record,
):
    case_id = evaluation_record.case.id
    earlier = evaluation_record.model_copy(update={"run_number": 2})
    fixture = tmp_path / "duplicated.jsonl"
    fixture.write_text(
        earlier.model_dump_json() + "\n" + evaluation_record.model_dump_json(), encoding="utf-8"
    )

    records = load_latest_records(fixture, "reliable")
    summary = summarize_variant(records)

    assert list(records) == [case_id]
    assert summary["case_count"] == 1
    assert summary["success_count"] == 1
    assert records[case_id].run_number == 1


def test_old_log_preserves_evidence_check_failure(tmp_path, evaluation_record):
    import json

    row = evaluation_record.model_dump(mode="json")
    row["objective"].pop("citation_check_failed")
    row["errors"] = [{"stage": "report_citations", "kind": "invalid_input",
                      "message": "Unavailable source", "retryable": False}]
    path = tmp_path / "old.jsonl"
    path.write_text(json.dumps(row), encoding="utf-8")
    assert summarize_variant(load_latest_records(path, "reliable"))["hard_gate_pass_count"] == 0
