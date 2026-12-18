"""Synthetic records keep offline checks independent of private run logs."""

import os
from datetime import datetime, timezone
from pathlib import Path

import pytest

# Test prompts and local fixtures should stay offline with a live .env present.
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

from evaluation.metrics import calculate_objective_metrics
from evaluation.schemas import EvaluationCase, EvaluationRecord, EvaluationSource, TrajectoryMetrics


@pytest.fixture
def evaluation_record():
    dataset = Path(__file__).parents[1] / "evaluation" / "dataset.jsonl"
    case = EvaluationCase.model_validate_json(dataset.read_text(encoding="utf8").splitlines()[0])
    source = EvaluationSource(
        source_id="test", title="Example", url="https://example.org", provider="test"
    )
    report = "A sample claim with evidence [1]."
    now = datetime.now(timezone.utc)
    return EvaluationRecord(
        case=case, agent_model="offline", run_number=1, started_at=now, finished_at=now,
        sources=[source], final_report=report, trajectory=TrajectoryMetrics(),
        objective=calculate_objective_metrics("success", report, [source], [], 1),
    )
