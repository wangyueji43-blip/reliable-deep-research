"""LLM-as-a-judge scoring for completed evaluation records."""

import asyncio
import os

from time import perf_counter

from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
)
from pydantic import (
    Field,
)

from evaluation.metrics import (
    calculate_trajectory_metrics,
    evaluate_hard_gates,
)
from evaluation.schemas import (
    EvaluationRecord,
    JudgeEvaluation,
    QualityScores,
)
from evaluation.tracing import (
    EvaluationTraceCollector,
)
from reliable_research.model import (
    get_chat_model,
)


class JudgeResponse(QualityScores):
    """Only the fields the judge model should decide."""

    critical_issues: list[str] = Field(
        default_factory=list,
    )
    explanation: str = Field(
        min_length=1,
    )


def build_judge_prompt(
    record: EvaluationRecord,
) -> str:
    """Build a bounded prompt containing rubric and evidence."""

    source_context = "\n\n".join(
        (
            f"[{index}] {source.title}\n"
            f"URL: {source.url}\n"
            f"Evidence: {source.snippet[:250]}"
        )
        for index, source in enumerate(
            record.sources[:8],
            start=1,
        )
    )

    return (
        f"Question:\n{record.case.question}\n\n"
        "Expected concepts:\n- "
        + "\n- ".join(
            record.case.expected_concepts
        )
        + "\n\nEvaluation focus:\n- "
        + "\n- ".join(
            record.case.evaluation_focus
        )
        + f"\n\nReport:\n{record.final_report or ''}\n\n"
        f"Available evidence:\n{source_context}\n\n"
        "Score each dimension from 1 to 5. Completeness means "
        "coverage of expected concepts. Groundedness means claims "
        "are supported by supplied evidence. Citation correctness "
        "means numbered citations refer to relevant supplied sources. "
        "Coherence means the answer is logically organized. Instruction "
        "following means it directly answers the question and respects "
        "important safety limitations. Be strict and concise."
    )


async def evaluate_with_judge(
    record: EvaluationRecord,
    timeout_seconds: float = 120.0,
) -> JudgeEvaluation | None:
    """Score one record; return None if no report or judge failure."""

    if not record.final_report:
        return None

    collector = EvaluationTraceCollector()
    started = perf_counter()

    try:
        response = await asyncio.wait_for(
            get_chat_model()
            .with_structured_output(
                JudgeResponse
            )
            .ainvoke(
                [
                    SystemMessage(
                        content=(
                            "You are an independent evaluator of "
                            "research-agent reports. Judge only from "
                            "the supplied question, rubric, report, "
                            "and evidence. Do not repair the report."
                        )
                    ),
                    HumanMessage(
                        content=build_judge_prompt(
                            record
                        )
                    ),
                ],
                config={
                    "callbacks": [collector],
                },
            ),
            timeout=timeout_seconds,
        )
    except Exception:
        return None

    duration_seconds = perf_counter() - started
    token_usage = calculate_trajectory_metrics(
        collector.events
    ).token_usage
    hard_gates = evaluate_hard_gates(
        record.objective
    )

    return JudgeEvaluation(
        **response.model_dump(),
        judge_model=(
            os.getenv("LLM_MODEL")
            or "unknown_model"
        ),
        passed_hard_gates=hard_gates.passed,
        duration_seconds=duration_seconds,
        token_usage=token_usage,
    )
