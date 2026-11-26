"""Tests for exception classification and retry policy."""

import asyncio

import pytest

from reliable_research.error_handling import (
    classify_exception,
    execute_with_retry,
)
from reliable_research.state import (
    ErrorKind,
)


@pytest.fixture
def anyio_backend():
    return "asyncio"


def test_token_limit_error_is_not_retryable():
    error = classify_exception(
        exception=RuntimeError(
            "maximum context length exceeded"
        ),
        stage="compress_research",
    )

    assert error.kind == ErrorKind.TOKEN_LIMIT
    assert error.retryable is False
    assert error.stage == "compress_research"


def test_timeout_error_is_retryable():
    error = classify_exception(
        exception=TimeoutError(
            "provider timed out"
        ),
        stage="researcher_tools",
        tool_name="search",
    )

    assert error.kind == ErrorKind.TIMEOUT
    assert error.retryable is True
    assert error.tool_name == "search"


@pytest.mark.anyio
async def test_retry_succeeds_after_transient_timeout():
    attempts = 0

    async def operation() -> str:
        nonlocal attempts
        attempts += 1

        if attempts == 1:
            raise TimeoutError(
                "temporary timeout"
            )

        return "success"

    result = await execute_with_retry(
        operation=operation,
        stage="test_stage",
        timeout_seconds=1,
        max_retries=2,
        base_delay_seconds=0,
        max_delay_seconds=0,
    )

    assert result.succeeded is True
    assert result.value == "success"
    assert result.attempts == 2
    assert attempts == 2
    assert len(result.errors) == 1
    assert result.errors[0].kind == (
        ErrorKind.TIMEOUT
    )


@pytest.mark.anyio
async def test_non_retryable_error_stops_immediately():
    attempts = 0

    async def operation() -> str:
        nonlocal attempts
        attempts += 1
        raise RuntimeError(
            "maximum context length exceeded"
        )

    result = await execute_with_retry(
        operation=operation,
        stage="test_stage",
        timeout_seconds=1,
        max_retries=3,
        base_delay_seconds=0,
        max_delay_seconds=0,
    )

    assert result.succeeded is False
    assert result.value is None
    assert result.attempts == 1
    assert attempts == 1
    assert len(result.errors) == 1
    assert result.errors[0].kind == (
        ErrorKind.TOKEN_LIMIT
    )


@pytest.mark.anyio
async def test_retry_exhaustion_records_each_attempt():
    attempts = 0

    async def operation() -> str:
        nonlocal attempts
        attempts += 1
        raise TimeoutError(
            "provider remains unavailable"
        )

    result = await execute_with_retry(
        operation=operation,
        stage="test_stage",
        timeout_seconds=1,
        max_retries=2,
        base_delay_seconds=0,
        max_delay_seconds=0,
    )

    assert result.succeeded is False
    assert result.attempts == 3
    assert attempts == 3
    assert len(result.errors) == 3
    assert [
        error.attempt
        for error in result.errors
    ] == [1, 2, 3]


@pytest.mark.anyio
async def test_wrapper_generated_timeout_is_classified():
    async def slow_operation() -> str:
        await asyncio.sleep(0.05)
        return "too late"

    result = await execute_with_retry(
        operation=slow_operation,
        stage="timeout_stage",
        timeout_seconds=0.001,
        max_retries=0,
    )

    assert result.succeeded is False
    assert len(result.errors) == 1
    assert result.errors[0].kind == (
        ErrorKind.TIMEOUT
    )
    assert result.errors[0].retryable is True
