"""Tests for evaluation dataset and schemas."""

import json

from pathlib import (
    Path,
)

from evaluation.schemas import (
    EvaluationCase,
)


def test_dataset_matches_evaluation_schema():
    dataset_path = (
        Path(__file__).parents[1]
        / "evaluation"
        / "dataset.jsonl"
    )

    cases = [
        EvaluationCase.model_validate(
            json.loads(line)
        )
        for line in dataset_path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    assert len(cases) == 15
    assert len(
        {
            case.id
            for case in cases
        }
    ) == len(cases)


def test_quality_scores_reject_out_of_range():
    from pydantic import ValidationError

    from evaluation.schemas import (
        JudgeEvaluation,
    )

    try:
        JudgeEvaluation(
            completeness=6,
            groundedness=5,
            citation_correctness=5,
            coherence=5,
            instruction_following=5,
            judge_model="fake-judge",
            passed_hard_gates=True,
            explanation="invalid score test",
        )
    except ValidationError:
        return

    raise AssertionError(
        "Scores above five must be rejected."
    )
