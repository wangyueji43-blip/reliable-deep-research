"""Diagnose compression-model latency without running the full graph."""

import argparse
import asyncio

from time import perf_counter

from evaluation.metrics import (
    calculate_trajectory_metrics,
)
from evaluation.tracing import (
    EvaluationTraceCollector,
)
from reliable_research.researcher import (
    compress_research_node,
)
from reliable_research.state import (
    Source,
)


RESEARCH_TASK = (
    "解释 LangGraph 中 State、Node 和 Reducer 如何协作，"
    "并说明 Reducer 对并行状态更新的价值。"
)

RAW_NOTES = [
    (
        "Title: LangGraph Graph API\n"
        "URL: https://docs.langchain.com/oss/python/langgraph/graph-api\n"
        "Content: StateGraph uses a shared state schema. Nodes receive "
        "the current state and return partial updates. Each state field "
        "may define a reducer that controls how an incoming update is "
        "combined with the existing value. Without a reducer, a new value "
        "normally replaces the old value. "
    )
    * 4,
    (
        "Title: LangGraph State documentation\n"
        "URL: https://docs.langchain.com/oss/python/langgraph/graph-api-state\n"
        "Content: Annotated fields can associate a reducer with a state "
        "channel. List concatenation reducers preserve contributions from "
        "multiple nodes instead of allowing later updates to overwrite "
        "earlier updates. "
    )
    * 4,
    (
        "Title: LangGraph StateGraph reference\n"
        "URL: https://reference.langchain.com/python/langgraph/graph/state/StateGraph\n"
        "Content: A node returns a partial state update. Reducers provide "
        "the merge policy used when applying updates to individual keys. "
        "This is important when multiple branches contribute to the same "
        "accumulating field. "
    )
    * 4,
]

SOURCES = [
    Source(
        source_id="graph-api",
        title="LangGraph Graph API",
        url=(
            "https://docs.langchain.com/oss/python/"
            "langgraph/graph-api"
        ),
        snippet="StateGraph nodes return partial state updates.",
        provider="diagnostic_fixture",
    ),
    Source(
        source_id="state-docs",
        title="LangGraph State documentation",
        url=(
            "https://docs.langchain.com/oss/python/"
            "langgraph/graph-api-state"
        ),
        snippet="Reducers control how state updates are combined.",
        provider="diagnostic_fixture",
    ),
]


async def run_attempt(
    attempt: int,
    timeout_seconds: float,
    max_output_tokens: int,
) -> None:
    collector = EvaluationTraceCollector()
    config = {
        "callbacks": [collector],
        "configurable": {
            "compression_timeout_seconds": (
                timeout_seconds
            ),
            "max_compression_retries": 0,
            "max_compression_input_chars": 2000,
            "max_compression_output_tokens": (
                max_output_tokens
            ),
        },
    }

    started = perf_counter()
    update = await compress_research_node(
        {
            "research_task": RESEARCH_TASK,
            "raw_notes": RAW_NOTES,
            "sources": SOURCES,
        },
        config=config,
    )
    elapsed = perf_counter() - started
    metrics = calculate_trajectory_metrics(
        collector.events
    )
    errors = update.get("errors", [])
    compressed = update.get(
        "compressed_research",
        "",
    )

    print(f"\nAttempt {attempt}")
    print(f"- Elapsed: {elapsed:.2f}s")
    print(f"- Status: {update.get('run_status')}")
    print(f"- Errors: {len(errors)}")
    print(f"- Output characters: {len(compressed)}")
    print(
        "- Tokens: "
        f"{metrics.token_usage.total_tokens}"
    )

    for error in errors:
        print(
            f"  - {error.kind.value}: "
            f"{error.message}"
        )


async def async_main(
    attempts: int,
    timeout_seconds: float,
    max_output_tokens: int,
) -> None:
    for attempt in range(1, attempts + 1):
        await run_attempt(
            attempt=attempt,
            timeout_seconds=timeout_seconds,
            max_output_tokens=max_output_tokens,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--attempts",
        type=int,
        default=3,
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=90.0,
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=1200,
    )
    args = parser.parse_args()

    asyncio.run(
        async_main(
            attempts=args.attempts,
            timeout_seconds=args.timeout_seconds,
            max_output_tokens=(
                args.max_output_tokens
            ),
        )
    )


if __name__ == "__main__":
    main()
