"""Run the research graph against the evaluation dataset."""

import argparse
import asyncio
import json
import os

from datetime import (
    datetime,
    timezone,
)
from pathlib import (
    Path,
)
from time import (
    perf_counter,
)
from typing import (
    Any,
)

from langchain_core.messages import (
    HumanMessage,
)

from evaluation.metrics import (
    calculate_objective_metrics,
    calculate_trajectory_metrics,
    evaluate_hard_gates,
)
from evaluation.judge import (
    evaluate_with_judge,
)
from evaluation.schemas import (
    EvaluationCase,
    EvaluationError,
    EvaluationRecord,
    EvaluationSource,
)
from evaluation.tracing import (
    EvaluationTraceCollector,
)
from evaluation.variants import (
    VARIANTS,
    get_evaluation_variant,
)
from reliable_research.state import (
    ResearchOutputState,
    RunStatus,
)


DEFAULT_DATASET_PATH = (
    Path(__file__).with_name(
        "dataset.jsonl"
    )
)


def utc_now() -> datetime:
    return datetime.now(
        timezone.utc
    )


def load_cases(
    dataset_path: Path,
    case_ids: set[str] | None = None,
    limit: int | None = None,
) -> list[EvaluationCase]:
    """Load and optionally filter JSONL cases."""

    cases = [
        EvaluationCase.model_validate(
            json.loads(line)
        )
        for line in dataset_path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    if case_ids:
        cases = [
            case
            for case in cases
            if case.id in case_ids
        ]

        missing_ids = case_ids - {
            case.id
            for case in cases
        }

        if missing_ids:
            raise ValueError(
                "Unknown evaluation case IDs: "
                + ", ".join(
                    sorted(missing_ids)
                )
            )

    if limit is not None:
        cases = cases[:limit]

    return cases


def load_reusable_records(
    paths: list[Path],
    variant_name: str,
) -> dict[str, EvaluationRecord]:
    """Load previous hard-gate-passing records by case ID."""

    records: dict[str, EvaluationRecord] = {}

    for path in paths:
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines():
            if not line.strip():
                continue

            record = EvaluationRecord.model_validate(
                json.loads(line)
            )
            if record.agent_model != os.getenv("LLM_MODEL", "unknown_model"):
                continue
            if any(error.stage == "report_citations" for error in record.errors):
                continue
            if record.agent_variant != variant_name:
                continue
            if not evaluate_hard_gates(
                record.objective
            ).passed:
                continue
            records[record.case.id] = record

    return records


def event_status(
    update: Any,
) -> str | None:
    """Extract a compact status from one node update."""

    if not isinstance(update, dict):
        return None

    status = update.get("run_status")

    return (
        status.value
        if hasattr(status, "value")
        else str(status)
        if status is not None
        else None
    )


async def run_case(
    case: EvaluationCase,
    run_number: int,
    run_timeout_seconds: float,
    variant_name: str,
) -> EvaluationRecord:
    """Execute one case and return one complete record."""

    collector = EvaluationTraceCollector()
    started_at = utc_now()
    timer_started = perf_counter()
    final_state: ResearchOutputState | None = None
    execution_errors: list[EvaluationError] = []

    variant = get_evaluation_variant(
        variant_name
    )

    configurable = {
        "tool_timeout_seconds": 45.0,
        "model_timeout_seconds": 120.0,
        "retry_base_delay_seconds": 0.5,
        "retry_max_delay_seconds": 8.0,
        "allow_partial_results": True,
        "total_run_time_budget_seconds": (
            run_timeout_seconds
        ),
    }
    configurable.update(
        variant.config_overrides
    )

    config = {
        "callbacks": [collector],
        "run_name": f"research-eval/{variant.name}/{case.id}",
        "tags": ["research-eval", variant.name],
        "metadata": {"case_id": case.id, "run_number": run_number},
        "configurable": configurable,
    }

    async def stream_graph() -> None:
        nonlocal final_state

        async for event in variant.graph.astream(
            {
                "messages": [
                    HumanMessage(
                        content=case.question,
                    )
                ]
            },
            config=config,
            stream_mode=[
                "updates",
                "values",
            ],
            subgraphs=True,
            version="v2",
        ):
            event_type = event["type"]
            namespace = event["ns"]
            data = event["data"]

            if event_type == "updates":
                for node_name, update in data.items():
                    collector.add_node_event(
                        name=node_name,
                        status=event_status(update),
                        namespace=namespace,
                    )

            elif event_type == "values" and not namespace:
                final_state = (
                    data
                    if isinstance(
                        data,
                        ResearchOutputState,
                    )
                    else ResearchOutputState.model_validate(
                        data
                    )
                )

    try:
        await asyncio.wait_for(
            stream_graph(),
            timeout=run_timeout_seconds,
        )
    except asyncio.TimeoutError:
        execution_errors.append(
            EvaluationError(
                kind="timeout",
                message=(
                    "The complete graph exceeded the "
                    f"{run_timeout_seconds:.0f}-second "
                    "evaluation budget."
                ),
                stage="evaluation_runner",
                retryable=True,
            )
        )
    except Exception as exception:
        execution_errors.append(
            EvaluationError(
                kind="internal",
                message=(
                    f"{type(exception).__name__}: "
                    f"{exception}"
                ),
                stage="evaluation_runner",
                retryable=False,
            )
        )

    duration_seconds = (
        perf_counter()
        - timer_started
    )
    finished_at = utc_now()

    final_report = (
        final_state.final_report
        if final_state is not None
        else None
    )
    sources = (
        final_state.sources
        if final_state is not None
        else []
    )
    graph_errors = (
        [
            EvaluationError.model_validate(
                error.model_dump(
                    mode="json"
                )
            )
            for error in final_state.errors
        ]
        if final_state is not None
        else []
    )
    all_errors = graph_errors + execution_errors
    run_status = (
        RunStatus.FAILED
        if execution_errors
        else final_state.run_status
        if final_state is not None
        else RunStatus.FAILED
    )

    objective = calculate_objective_metrics(
        run_status=run_status,
        final_report=final_report,
        sources=sources,
        errors=all_errors,
        duration_seconds=duration_seconds,
    )

    trajectory = calculate_trajectory_metrics(
        collector.events
    )

    return EvaluationRecord(
        case=case,
        agent_variant=variant.name,
        run_number=run_number,
        agent_model=(
            os.getenv("LLM_MODEL")
            or "unknown_model"
        ),
        started_at=started_at,
        finished_at=finished_at,
        final_report=final_report,
        sources=[
            EvaluationSource.model_validate(
                source.model_dump(
                    mode="json"
                )
            )
            for source in sources
        ],
        errors=all_errors,
        objective=objective,
        trajectory=trajectory,
        trace_events=collector.events,
    )


def print_report_card(
    record: EvaluationRecord,
) -> None:
    """Print one concise evaluation report card."""

    gates = evaluate_hard_gates(
        record.objective
    )

    print("\n==============================")
    print(f"Case: {record.case.id}")
    print(f"Variant: {record.agent_variant}")
    print("==============================")
    print(
        "Hard gates:",
        "PASS" if gates.passed else "FAIL",
    )

    for issue in gates.issues:
        print(f"- {issue}")

    objective = record.objective
    trajectory = record.trajectory

    print("\nObjective metrics:")
    print(f"- Status: {objective.run_status.value}")
    print(f"- Sources: {objective.source_count}")
    print(f"- Unique sources: {objective.unique_source_count}")
    print(f"- Citations: {objective.citation_count}")
    print(f"- Errors: {objective.error_count}")
    print(
        "- Duration: "
        f"{objective.duration_seconds:.2f}s"
    )

    print("\nTrajectory metrics:")
    print(
        "- Node executions: "
        f"{trajectory.node_execution_count}"
    )
    print(
        "- Model calls: "
        f"{trajectory.model_call_count}"
    )
    print(
        "- Tool calls: "
        f"{trajectory.tool_call_count}"
    )
    print(
        "- Retries: "
        f"{trajectory.retry_count}"
    )
    print(
        "- Tokens: "
        f"{trajectory.token_usage.total_tokens}"
    )

    if record.judge is not None:
        judge_scores = [
            record.judge.completeness,
            record.judge.groundedness,
            record.judge.citation_correctness,
            record.judge.coherence,
            record.judge.instruction_following,
        ]
        judge_average = sum(judge_scores) / len(
            judge_scores
        )
        print("\nLLM Judge:")
        print(f"- Average quality: {judge_average:.2f}/5")
        print(
            "- Judge tokens: "
            f"{record.judge.token_usage.total_tokens}"
        )
    else:
        print("\nLLM Judge: not run or unavailable")

    print("Human review: pending")


async def async_main(
    args: argparse.Namespace,
) -> None:
    cases = load_cases(
        dataset_path=args.dataset,
        case_ids=(
            set(args.case_id)
            if args.case_id
            else None
        ),
        limit=args.limit,
    )

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    reusable_records = load_reusable_records(
        args.reuse_results,
        variant_name=args.variant,
    )

    with args.output.open(
        "a",
        encoding="utf-8",
    ) as output_file:
        for case in cases:
            print(
                f"\nRunning case: {case.id}",
                flush=True,
            )

            record = reusable_records.get(
                case.id
            )

            if record is None or record.case != case:
                record = await run_case(
                    case=case,
                    run_number=args.run_number,
                    run_timeout_seconds=(
                        args.run_timeout_seconds
                    ),
                    variant_name=args.variant,
                )
            else:
                print(
                    "Reusing an existing agent run; "
                    "the graph will not be invoked.",
                    flush=True,
                )

            if (
                args.judge
                and record.judge is None
            ):
                record.judge = await evaluate_with_judge(
                    record
                )

            output_file.write(
                record.model_dump_json()
                + "\n"
            )
            output_file.flush()

            print_report_card(record)

    print(
        f"\nSaved evaluation results to: "
        f"{args.output}"
    )


def parse_args(
    default_variant: str = "reliable",
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run reliable research evaluation cases."
        )
    )
    parser.add_argument(
        "--variant",
        choices=sorted(VARIANTS),
        default=default_variant,
        help=(
            "Graph architecture and runtime policy to evaluate."
        ),
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--case-id",
        action="append",
        default=[],
        help=(
            "Run only this case ID. May be repeated."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--run-number",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--run-timeout-seconds",
        type=float,
        default=360.0,
        help=(
            "Maximum wall-clock time for one complete "
            "graph run. A timeout is saved as a failed "
            "evaluation record instead of aborting the suite."
        ),
    )
    parser.add_argument(
        "--judge",
        action="store_true",
        help=(
            "Run one bounded LLM judge call after each "
            "completed agent report."
        ),
    )
    parser.add_argument(
        "--reuse-results",
        type=Path,
        action="append",
        default=[],
        help=(
            "Reuse matching hard-gate-passing records from "
            "a previous JSONL file instead of invoking the "
            "agent again. Failed or incomplete cases are rerun."
        ),
    )

    args = parser.parse_args()

    if args.output is None:
        args.output = (
            Path(__file__).parent
            / "results"
            / f"{args.variant}_evaluation.jsonl"
        )

    return args


def main(
    default_variant: str = "reliable",
) -> None:
    asyncio.run(
        async_main(
            parse_args(
                default_variant=default_variant,
            )
        )
    )


if __name__ == "__main__":
    main()
