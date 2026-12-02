"""Deterministic, offline fault-injection scenarios."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Awaitable, Callable
from unittest.mock import patch

from reliable_research import nodes, researcher
from reliable_research.error_handling import (
    ExecutionResult,
    execute_model_call,
    execute_tool_call,
)
from reliable_research.state import ErrorKind, RunStatus, Source


class InjectedHTTPError(RuntimeError):
    """HTTP-like exception used without contacting a provider."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


class ScriptedOperation:
    """Fail a fixed number of calls, then return a value."""

    def __init__(
        self,
        failure_factory: Callable[[], BaseException],
        failures_before_success: int,
        success_value: str = "injected operation recovered",
    ) -> None:
        self.failure_factory = failure_factory
        self.failures_before_success = failures_before_success
        self.success_value = success_value
        self.call_count = 0

    async def __call__(self) -> str:
        self.call_count += 1

        if self.call_count <= self.failures_before_success:
            raise self.failure_factory()

        return self.success_value


class AlwaysTimeoutModel:
    """Model-compatible fake that never contacts an API."""

    def bind(self, **_: Any) -> "AlwaysTimeoutModel":
        return self

    async def ainvoke(
        self,
        _: list[Any],
        config: dict[str, Any] | None = None,
    ) -> Any:
        del config
        raise TimeoutError("Injected model timeout.")


@dataclass
class FaultResult:
    """Serializable result for one injected failure."""

    scenario_id: str
    variant: str
    target: str
    expected_behavior: str
    succeeded: bool
    attempts: int
    operation_calls: int
    error_kinds: list[str]
    passed: bool


@dataclass
class FallbackResult:
    """Serializable result for one degradation scenario."""

    scenario_id: str
    run_status: str
    fallback_generated: bool
    evidence_preserved: bool
    error_kinds: list[str]
    passed: bool


def runtime_config(variant: str) -> dict[str, Any]:
    """Return the retry policy used by one comparison variant."""

    if variant == "multi_agent":
        model_retries = 0
        tool_retries = 0
    elif variant == "reliable":
        model_retries = 1
        tool_retries = 2
    else:
        raise ValueError(f"Unknown fault-injection variant: {variant}")

    return {
        "configurable": {
            "model_timeout_seconds": 1.0,
            "tool_timeout_seconds": 1.0,
            "max_model_retries": model_retries,
            "max_tool_retries": tool_retries,
            "retry_base_delay_seconds": 0.0,
            "retry_max_delay_seconds": 0.001,
            "compression_timeout_seconds": 1.0,
            "max_compression_retries": 0,
            "report_timeout_seconds": 1.0,
            "max_report_retries": 0,
        }
    }


async def run_retry_scenario(
    *,
    scenario_id: str,
    target: str,
    failure_factory: Callable[[], BaseException],
    transient: bool,
    variant: str,
) -> FaultResult:
    """Execute one failure through the production retry wrappers."""

    operation = ScriptedOperation(
        failure_factory=failure_factory,
        failures_before_success=(1 if transient else 100),
    )
    config = runtime_config(variant)

    execution: ExecutionResult[str]

    if target == "model":
        execution = await execute_model_call(
            operation=operation,
            config=config,
            stage=scenario_id,
        )
    elif target == "tool":
        execution = await execute_tool_call(
            operation=operation,
            config=config,
            stage=scenario_id,
            tool_name="injected_search_tool",
        )
    else:
        raise ValueError(f"Unknown target: {target}")

    if transient and variant == "reliable":
        expected_behavior = "retry_then_succeed"
        passed = (
            execution.succeeded
            and execution.attempts == 2
            and operation.call_count == 2
        )
    else:
        expected_behavior = (
            "fail_without_retry"
            if not transient
            else "fail_on_first_attempt"
        )
        passed = (
            not execution.succeeded
            and execution.attempts == 1
            and operation.call_count == 1
        )

    return FaultResult(
        scenario_id=scenario_id,
        variant=variant,
        target=target,
        expected_behavior=expected_behavior,
        succeeded=execution.succeeded,
        attempts=execution.attempts,
        operation_calls=operation.call_count,
        error_kinds=[error.kind.value for error in execution.errors],
        passed=passed,
    )


async def run_compression_fallback() -> FallbackResult:
    """Force compression failure and verify raw evidence fallback."""

    state = {
        "research_task": "Explain checkpoint recovery.",
        "raw_notes": [
            "Checkpoint evidence A: state is saved by thread ID.",
            "Checkpoint evidence B: execution can resume after interruption.",
        ],
        "sources": [],
    }

    with patch.object(
        researcher,
        "get_compression_model",
        return_value=AlwaysTimeoutModel(),
    ):
        update = await researcher.compress_research_node(
            state,
            config=runtime_config("reliable"),
        )

    fallback = update.get("compressed_research", "")
    evidence_preserved = (
        "evidence A" in fallback
        and "evidence B" in fallback
    )
    error_kinds = [
        error.kind.value
        for error in update.get("errors", [])
    ]
    passed = (
        update.get("run_status") == RunStatus.PARTIAL
        and evidence_preserved
        and error_kinds == [ErrorKind.TIMEOUT.value]
    )

    return FallbackResult(
        scenario_id="compression_always_times_out",
        run_status=update.get("run_status").value,
        fallback_generated=bool(fallback),
        evidence_preserved=evidence_preserved,
        error_kinds=error_kinds,
        passed=passed,
    )


async def run_report_fallback() -> FallbackResult:
    """Force report failure and verify evidence-only report fallback."""

    source = Source(
        source_id="fault-source-1",
        title="Checkpoint documentation",
        url="https://example.com/checkpoint",
        snippet="A checkpoint preserves graph state.",
        provider="fault_injection",
    )
    state = {
        "research_brief": "Explain checkpoint recovery.",
        "research_results": [
            "Checkpoint evidence is preserved before report generation."
        ],
        "sources": [source],
        "errors": [],
        "run_status": RunStatus.RUNNING,
    }

    with patch.object(
        nodes,
        "get_report_model",
        return_value=AlwaysTimeoutModel(),
    ):
        update = await nodes.write_report_node(
            state,
            config=runtime_config("reliable"),
        )

    fallback = update.get("final_report", "")
    evidence_preserved = (
        "Checkpoint evidence" in fallback
        and "https://example.com/checkpoint" in fallback
    )
    error_kinds = [
        error.kind.value
        for error in update.get("errors", [])
    ]
    passed = (
        update.get("run_status") == RunStatus.PARTIAL
        and fallback.startswith("# Research report (degraded mode)")
        and evidence_preserved
        and error_kinds == [ErrorKind.TIMEOUT.value]
    )

    return FallbackResult(
        scenario_id="report_always_times_out",
        run_status=update.get("run_status").value,
        fallback_generated=bool(fallback),
        evidence_preserved=evidence_preserved,
        error_kinds=error_kinds,
        passed=passed,
    )


async def run_fault_injection_suite() -> dict[str, Any]:
    """Run all offline scenarios and return one JSON-safe report."""

    definitions = [
        (
            "model_timeout_once",
            "model",
            lambda: TimeoutError("Injected transient timeout."),
            True,
        ),
        (
            "tool_connection_error_once",
            "tool",
            lambda: ConnectionError("Injected connection failure."),
            True,
        ),
        (
            "model_rate_limit_once",
            "model",
            lambda: InjectedHTTPError(429, "Injected rate limit."),
            True,
        ),
        (
            "model_authentication_error",
            "model",
            lambda: InjectedHTTPError(401, "Injected invalid API key."),
            False,
        ),
        (
            "tool_unknown_error",
            "tool",
            lambda: RuntimeError("Injected unknown tool."),
            False,
        ),
    ]

    retry_results: list[FaultResult] = []

    for scenario_id, target, factory, transient in definitions:
        for variant in ("multi_agent", "reliable"):
            retry_results.append(
                await run_retry_scenario(
                    scenario_id=scenario_id,
                    target=target,
                    failure_factory=factory,
                    transient=transient,
                    variant=variant,
                )
            )

    fallback_results = [
        await run_compression_fallback(),
        await run_report_fallback(),
    ]
    all_passed = (
        all(result.passed for result in retry_results)
        and all(result.passed for result in fallback_results)
    )

    return {
        "suite": "offline_fault_injection_v1",
        "uses_external_api": False,
        "all_passed": all_passed,
        "retry_results": [asdict(result) for result in retry_results],
        "fallback_results": [asdict(result) for result in fallback_results],
    }
