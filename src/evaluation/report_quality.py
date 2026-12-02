"""Deterministic and blind pairwise report-quality evaluation."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re

from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from evaluation.generate_comparison_report import (
    DEFAULT_VARIANT_FILES,
    load_latest_records,
    validate_case_sets,
)
from evaluation.metrics import CITATION_PATTERN
from evaluation.schemas import EvaluationRecord
from evaluation.tracing import EvaluationTraceCollector
from evaluation.metrics import calculate_trajectory_metrics
from reliable_research.error_handling import execute_with_retry


RESULTS_DIR = Path(__file__).parent / "results"
DEFAULT_DETERMINISTIC_OUTPUT = (
    RESULTS_DIR / "report_quality_deterministic.json"
)
DEFAULT_PAIRWISE_OUTPUT = RESULTS_DIR / "pairwise_quality_results.jsonl"
DEFAULT_REPORT_OUTPUT = RESULTS_DIR / "report_quality_comparison.md"

COMPARISONS = (
    ("linear", "reliable"),
    ("multi_agent", "reliable"),
)

class QualityDimensionScores(BaseModel):
    """Strict 1-5 rubric for one anonymous report."""

    completeness: int = Field(ge=1, le=5)
    groundedness: int = Field(ge=1, le=5)
    citation_correctness: int = Field(ge=1, le=5)
    source_quality: int = Field(ge=1, le=5)
    analysis_depth: int = Field(ge=1, le=5)
    clarity_and_concision: int = Field(ge=1, le=5)


class PairwiseJudgeResponse(BaseModel):
    """Blind comparison returned by the judge model."""

    report_a: QualityDimensionScores
    report_b: QualityDimensionScores
    winner: Literal["A", "B", "tie"]
    critical_issues_a: list[str] = Field(default_factory=list)
    critical_issues_b: list[str] = Field(default_factory=list)
    explanation: str = Field(min_length=1)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def deterministic_order(
    case_id: str,
    left_variant: str,
    right_variant: str,
) -> tuple[str, str]:
    """Blindly alternate A/B positions with a stable hash."""

    digest = hashlib.sha256(
        f"{case_id}:{left_variant}:{right_variant}:v1".encode("utf-8")
    ).digest()

    if digest[0] % 2 == 0:
        return left_variant, right_variant

    return right_variant, left_variant


def report_units(report: str) -> list[str]:
    """Split a report into non-trivial textual units."""

    units = [
        unit.strip()
        for unit in re.split(r"[。！？!?\n]+", report)
        if len(unit.strip()) >= 12
        and not unit.strip().startswith("#")
    ]
    return units


def deterministic_report_metrics(
    record: EvaluationRecord,
) -> dict[str, Any]:
    """Calculate report-structure metrics without semantic claims."""

    report = record.final_report or ""
    citation_numbers = [
        int(match)
        for match in CITATION_PATTERN.findall(report)
    ]
    valid_numbers = [
        number
        for number in citation_numbers
        if 1 <= number <= len(record.sources)
    ]
    invalid_numbers = [
        number
        for number in citation_numbers
        if number < 1 or number > len(record.sources)
    ]
    units = report_units(report)
    cited_units = [
        unit
        for unit in units
        if CITATION_PATTERN.search(unit)
    ]
    unique_cited_sources = set(valid_numbers)

    return {
        "case_id": record.case.id,
        "variant": record.agent_variant,
        "report_generated": bool(report.strip()),
        "report_char_count": len(report),
        "source_count": len(record.sources),
        "citation_count": len(citation_numbers),
        "valid_citation_count": len(valid_numbers),
        "invalid_citation_count": len(invalid_numbers),
        "unique_cited_source_count": len(unique_cited_sources),
        "cited_source_coverage": (
            len(unique_cited_sources) / len(record.sources)
            if record.sources
            else 0.0
        ),
        "text_unit_count": len(units),
        "cited_text_unit_count": len(cited_units),
        "cited_text_unit_ratio": (
            len(cited_units) / len(units)
            if units
            else 0.0
        ),
    }


def aggregate_deterministic_metrics(
    metrics: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate structural metrics by variant."""

    by_variant: dict[str, list[dict[str, Any]]] = {}

    for item in metrics:
        by_variant.setdefault(item["variant"], []).append(item)

    summary: dict[str, Any] = {}
    average_fields = (
        "report_char_count",
        "source_count",
        "citation_count",
        "invalid_citation_count",
        "unique_cited_source_count",
        "cited_source_coverage",
        "cited_text_unit_ratio",
    )

    for variant, items in by_variant.items():
        count = len(items)
        summary[variant] = {
            "case_count": count,
            "reports_generated": sum(
                item["report_generated"] for item in items
            ),
            "averages": {
                field: (
                    sum(float(item[field]) for item in items) / count
                    if count
                    else 0.0
                )
                for field in average_fields
            },
        }

    return summary


def build_pairwise_prompt(
    left: EvaluationRecord,
    right: EvaluationRecord,
) -> str:
    """Build a blind prompt without architecture or variant names."""

    case = left.case
    return (
        f"Question:\n{case.question}\n\n"
        "Expected concepts:\n- "
        + "\n- ".join(case.expected_concepts)
        + "\n\nREPORT A:\n"
        + (left.final_report or "[NO REPORT]")
        + "\n\nREPORT B:\n"
        + (right.final_report or "[NO REPORT]")
        + "\n\nJudge the reports independently before choosing a winner. "
        "Evaluate only what is visible in the final reports. Completeness "
        "means coverage of the expected concepts. Groundedness means claims "
        "are qualified and tied to cited evidence rather than asserted "
        "without support. Citation correctness means citation markers and "
        "the report's own source list are internally consistent. Source "
        "quality means the sources named in the report appear authoritative "
        "and relevant. Analysis depth rewards synthesis, limitations, and "
        "trade-offs rather than repetition. Clarity and concision penalizes "
        "irrelevant or repetitive text. Use a tie when neither report has a "
        "meaningful overall advantage. Do not infer missing evidence and do "
        "not repair either report."
    )


def build_judge_model(model_name: str | None) -> ChatOpenAI:
    """Build a separate judge client from existing provider settings."""

    env_path = Path(__file__).parents[1] / "reliable_research" / ".env"
    load_dotenv(env_path)
    selected_model = model_name or os.getenv("LLM_MODEL")
    api_key = os.getenv("LLM_API_KEY")
    base_url = os.getenv("LLM_BASE_URL")

    missing = [
        name
        for name, value in {
            "LLM_API_KEY": api_key,
            "LLM_BASE_URL": base_url,
            "LLM_MODEL": selected_model,
        }.items()
        if not value
    ]
    if missing:
        raise ValueError("Missing judge configuration: " + ", ".join(missing))

    return ChatOpenAI(
        api_key=api_key,
        base_url=base_url,
        model=selected_model,
        temperature=0,
    )


def pair_key(
    case_id: str,
    left_variant: str,
    right_variant: str,
) -> str:
    return f"{case_id}:{left_variant}:{right_variant}"


def load_completed_pairs(path: Path) -> dict[str, dict[str, Any]]:
    """Load the last completed pairwise record for resume support."""

    completed: dict[str, dict[str, Any]] = {}

    if not path.exists():
        return completed

    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        completed[record["pair_key"]] = record

    return completed


def automatic_missing_report_result(
    *,
    case_id: str,
    left_variant: str,
    right_variant: str,
    report_a_variant: str,
    report_b_variant: str,
    records: dict[str, EvaluationRecord],
) -> dict[str, Any] | None:
    """Choose the only generated report without spending a judge call."""

    a_has_report = bool(records[report_a_variant].final_report)
    b_has_report = bool(records[report_b_variant].final_report)

    if a_has_report == b_has_report:
        return None

    winner_label = "A" if a_has_report else "B"
    winner_variant = report_a_variant if a_has_report else report_b_variant
    return {
        "pair_key": pair_key(case_id, left_variant, right_variant),
        "case_id": case_id,
        "left_variant": left_variant,
        "right_variant": right_variant,
        "report_a_variant": report_a_variant,
        "report_b_variant": report_b_variant,
        "mode": "automatic_missing_report",
        "winner_label": winner_label,
        "winner_variant": winner_variant,
        "judge_model": None,
        "judge": None,
        "duration_seconds": 0.0,
        "token_usage": {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
        },
        "created_at": utc_now(),
    }


async def judge_pair(
    *,
    case_id: str,
    left_variant: str,
    right_variant: str,
    records: dict[str, EvaluationRecord],
    model: ChatOpenAI,
    model_name: str,
    timeout_seconds: float,
    max_retries: int,
) -> dict[str, Any]:
    """Run one bounded, blind pairwise judge call."""

    report_a_variant, report_b_variant = deterministic_order(
        case_id,
        left_variant,
        right_variant,
    )
    automatic = automatic_missing_report_result(
        case_id=case_id,
        left_variant=left_variant,
        right_variant=right_variant,
        report_a_variant=report_a_variant,
        report_b_variant=report_b_variant,
        records=records,
    )
    if automatic is not None:
        return automatic

    left = records[report_a_variant]
    right = records[report_b_variant]
    collector = EvaluationTraceCollector()
    started = perf_counter()
    structured_model = (
        model.bind(
            max_tokens=900,
            extra_body={"enable_thinking": False},
        ).with_structured_output(PairwiseJudgeResponse)
    )
    execution = await execute_with_retry(
        operation=lambda: structured_model.ainvoke(
            [
                SystemMessage(
                    content=(
                        "You are a strict, independent evaluator of research "
                        "reports. Report identities are hidden. Judge only "
                        "from the question, expected concepts, and the two "
                        "final reports. Return the requested concise rubric."
                    )
                ),
                HumanMessage(content=build_pairwise_prompt(left, right)),
            ],
            config={"callbacks": [collector]},
        ),
        stage="pairwise_report_judge",
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
        base_delay_seconds=0.5,
        max_delay_seconds=4.0,
    )
    duration = perf_counter() - started

    if not execution.succeeded or execution.value is None:
        return {
            "pair_key": pair_key(case_id, left_variant, right_variant),
            "case_id": case_id,
            "left_variant": left_variant,
            "right_variant": right_variant,
            "report_a_variant": report_a_variant,
            "report_b_variant": report_b_variant,
            "mode": "judge_failed",
            "winner_label": None,
            "winner_variant": None,
            "judge_model": model_name,
            "judge": None,
            "errors": [
                error.model_dump(mode="json") for error in execution.errors
            ],
            "duration_seconds": duration,
            "token_usage": {
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
            },
            "created_at": utc_now(),
        }

    response = execution.value
    winner_variant = (
        report_a_variant
        if response.winner == "A"
        else report_b_variant
        if response.winner == "B"
        else "tie"
    )
    token_usage = calculate_trajectory_metrics(
        collector.events
    ).token_usage
    return {
        "pair_key": pair_key(case_id, left_variant, right_variant),
        "case_id": case_id,
        "left_variant": left_variant,
        "right_variant": right_variant,
        "report_a_variant": report_a_variant,
        "report_b_variant": report_b_variant,
        "mode": "llm_judge",
        "winner_label": response.winner,
        "winner_variant": winner_variant,
        "judge_model": model_name,
        "judge": response.model_dump(mode="json"),
        "duration_seconds": duration,
        "token_usage": token_usage.model_dump(mode="json"),
        "created_at": utc_now(),
    }


def summarize_pairwise(
    records: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate wins and dimension scores without exposing A/B bias."""

    comparisons: dict[str, dict[str, Any]] = {}
    score_totals: dict[str, dict[str, float]] = {}
    score_counts: dict[str, int] = {}
    dimensions = tuple(QualityDimensionScores.model_fields)

    for item in records.values():
        comparison = (
            f"{item['left_variant']}_vs_{item['right_variant']}"
        )
        bucket = comparisons.setdefault(
            comparison,
            {
                "total": 0,
                "judged": 0,
                "judge_failed": 0,
                "wins": {
                    item["left_variant"]: 0,
                    item["right_variant"]: 0,
                    "tie": 0,
                },
            },
        )
        bucket["total"] += 1

        if item["mode"] == "judge_failed":
            bucket["judge_failed"] += 1
            continue

        bucket["judged"] += 1
        winner = item.get("winner_variant")
        if winner in bucket["wins"]:
            bucket["wins"][winner] += 1

        judge = item.get("judge")
        if not judge:
            continue

        for label, variant in (
            ("report_a", item["report_a_variant"]),
            ("report_b", item["report_b_variant"]),
        ):
            scores = judge[label]
            totals = score_totals.setdefault(
                variant,
                {dimension: 0.0 for dimension in dimensions},
            )
            for dimension in dimensions:
                totals[dimension] += float(scores[dimension])
            score_counts[variant] = score_counts.get(variant, 0) + 1

    average_scores = {
        variant: {
            dimension: total / score_counts[variant]
            for dimension, total in totals.items()
        }
        for variant, totals in score_totals.items()
    }
    return {
        "comparisons": comparisons,
        "average_scores": average_scores,
    }
