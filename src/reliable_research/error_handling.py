"""Shared exception classification for agent execution."""

from collections.abc import (
    Iterator,
)

from langchain_core.runnables import (
    RunnableConfig,
)
from langchain_core.callbacks.manager import (
    adispatch_custom_event,
)

from reliable_research.config import (
    ResearchConfig,
)

import asyncio
import random

from dataclasses import (
    dataclass,
)
from typing import (
    Awaitable,
    Callable,
    Generic,
    TypeVar,
)

import httpx

from mcp.shared.exceptions import (
    McpError,
)
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    RateLimitError,
)
from pydantic import (
    ValidationError,
)

from reliable_research.state import (
    AgentError,
    ErrorKind,
)


TOKEN_LIMIT_MARKERS = {
    "context_length_exceeded",
    "maximum context length",
    "context window",
    "too many tokens",
    "token limit",
    "max tokens",
}

UNKNOWN_TOOL_MARKERS = {
    "unknown tool",
    "tool not found",
    "method not found",
}

INVALID_INPUT_MARKERS = {
    "invalid params",
    "invalid parameters",
    "validation error",
    "invalid input",
}

#展开嵌套异常
def walk_exception_chain(
    exception: BaseException,
) -> Iterator[BaseException]:
    """Yield nested exceptions without duplication."""

    pending: list[BaseException] = [
        exception
    ]

    visited_ids: set[int] = set()

    while pending:
        current = pending.pop()

        current_id = id(
            current
        )

        if current_id in visited_ids:
            continue

        visited_ids.add(
            current_id
        )

        yield current

        nested_exceptions = getattr(
            current,
            "exceptions",
            None,
        )

        if isinstance(
            nested_exceptions,
            (
                list,
                tuple,
            ),
        ):
            pending.extend(
                nested_exceptions
            )

        cause = current.__cause__

        if cause is not None:
            pending.append(
                cause
            )

        context = current.__context__

        if (
            context is not None
            and context is not cause
        ):
            pending.append(
                context
            )


def get_exception_text(
    exceptions: list[BaseException],
) -> str:
    """Build searchable text from an exception chain."""

    return " | ".join(
        (
            f"{type(exception).__name__}: "
            f"{exception}"
        )
        for exception in exceptions
    ).lower()

#获取HTTP状态码
def get_http_status_code(
    exception: BaseException,
) -> int | None:
    """Extract an HTTP status code when available."""

    response = getattr(
        exception,
        "response",
        None,
    )

    status_code = getattr(
        response,
        "status_code",
        None,
    )

    if isinstance(
        status_code,
        int,
    ):
        return status_code

    direct_status_code = getattr(
        exception,
        "status_code",
        None,
    )

    if isinstance(
        direct_status_code,
        int,
    ):
        return direct_status_code

    return None


def contains_marker(
    text: str,
    markers: set[str],
) -> bool:
    """Return whether any marker occurs in text."""

    return any(
        marker in text
        for marker in markers
    )


def classify_exception(
    exception: BaseException,
    stage: str,
    tool_name: str | None = None,
    attempt: int = 1,
) -> AgentError:
    """Convert an exception into one AgentError."""

    exceptions = list(
        walk_exception_chain(
            exception
        )
    )

    exception_text = (
        get_exception_text(
            exceptions
        )
    )

    message = (
        f"{type(exception).__name__}: "
        f"{exception}"
    )

    if contains_marker(
        exception_text,
        TOKEN_LIMIT_MARKERS,
    ):
        return AgentError(
            kind=ErrorKind.TOKEN_LIMIT,
            message=message,
            stage=stage,
            retryable=False,
            tool_name=tool_name,
            attempt=attempt,
        )

    if any(
        isinstance(
            nested_exception,
            (
                TimeoutError,
                asyncio.TimeoutError,
                httpx.TimeoutException,
                APITimeoutError,
            ),
        )
        for nested_exception in exceptions
    ):
        return AgentError(
            kind=ErrorKind.TIMEOUT,
            message=message,
            stage=stage,
            retryable=True,
            tool_name=tool_name,
            attempt=attempt,
        )

    if any(
        isinstance(
            nested_exception,
            RateLimitError,
        )
        for nested_exception in exceptions
    ):
        return AgentError(
            kind=ErrorKind.RATE_LIMIT,
            message=message,
            stage=stage,
            retryable=True,
            tool_name=tool_name,
            attempt=attempt,
        )

    if any(
        isinstance(
            nested_exception,
            AuthenticationError,
        )
        for nested_exception in exceptions
    ):
        return AgentError(
            kind=ErrorKind.AUTH,
            message=message,
            stage=stage,
            retryable=False,
            tool_name=tool_name,
            attempt=attempt,
        )

    for nested_exception in exceptions:
        status_code = get_http_status_code(
            nested_exception
        )

        if status_code is None:
            continue

        if status_code in {
            401,
            403,
        }:
            return AgentError(
                kind=ErrorKind.AUTH,
                message=message,
                stage=stage,
                retryable=False,
                tool_name=tool_name,
                attempt=attempt,
            )

        if status_code == 429:
            return AgentError(
                kind=ErrorKind.RATE_LIMIT,
                message=message,
                stage=stage,
                retryable=True,
                tool_name=tool_name,
                attempt=attempt,
            )

        if status_code in {
            408,
            504,
        }:
            return AgentError(
                kind=ErrorKind.TIMEOUT,
                message=message,
                stage=stage,
                retryable=True,
                tool_name=tool_name,
                attempt=attempt,
            )

        if status_code in {
            400,
            404,
            409,
            422,
        }:
            return AgentError(
                kind=ErrorKind.INVALID_INPUT,
                message=message,
                stage=stage,
                retryable=False,
                tool_name=tool_name,
                attempt=attempt,
            )

        if status_code >= 500:
            return AgentError(
                kind=ErrorKind.INTERNAL,
                message=message,
                stage=stage,
                retryable=True,
                tool_name=tool_name,
                attempt=attempt,
            )

    if contains_marker(
        exception_text,
        UNKNOWN_TOOL_MARKERS,
    ):
        return AgentError(
            kind=ErrorKind.UNKNOWN_TOOL,
            message=message,
            stage=stage,
            retryable=False,
            tool_name=tool_name,
            attempt=attempt,
        )

    if (
        contains_marker(
            exception_text,
            INVALID_INPUT_MARKERS,
        )
        or any(
            isinstance(
                nested_exception,
                (
                    BadRequestError,
                    ValidationError,
                ),
            )
            for nested_exception in exceptions
        )
    ):
        return AgentError(
            kind=ErrorKind.INVALID_INPUT,
            message=message,
            stage=stage,
            retryable=False,
            tool_name=tool_name,
            attempt=attempt,
        )

    if any(
        isinstance(
            nested_exception,
            (
                APIConnectionError,
                httpx.RequestError,
                ConnectionError,
            ),
        )
        for nested_exception in exceptions
    ):
        return AgentError(
            kind=ErrorKind.CONNECTION,
            message=message,
            stage=stage,
            retryable=True,
            tool_name=tool_name,
            attempt=attempt,
        )

    if any(
        isinstance(
            nested_exception,
            (
                InternalServerError,
                APIStatusError,
            ),
        )
        for nested_exception in exceptions
    ):
        return AgentError(
            kind=ErrorKind.INTERNAL,
            message=message,
            stage=stage,
            retryable=True,
            tool_name=tool_name,
            attempt=attempt,
        )

    if any(
        isinstance(
            nested_exception,
            McpError,
        )
        for nested_exception in exceptions
    ):
        return AgentError(
            kind=ErrorKind.INTERNAL,
            message=message,
            stage=stage,
            retryable=True,
            tool_name=tool_name,
            attempt=attempt,
        )

    # 无法识别的异常可能是代码 Bug，
    # 不应该默认反复重试。
    return AgentError(
        kind=ErrorKind.INTERNAL,
        message=message,
        stage=stage,
        retryable=False,
        tool_name=tool_name,
        attempt=attempt,
    )


T = TypeVar(
    "T"
)


@dataclass
class ExecutionResult(
    Generic[T]
):
    """Result of one resilient execution."""

    succeeded: bool

    value: T | None

    errors: list[AgentError]

    attempts: int


async def execute_with_retry(
    operation: Callable[
        [],
        Awaitable[T],
    ],
    stage: str,
    timeout_seconds: float,
    max_retries: int,
    tool_name: str | None = None,
    base_delay_seconds: float = 0.5,
    max_delay_seconds: float = 8.0,
    runtime_config: RunnableConfig | None = None,
) -> ExecutionResult[T]:
    """Execute one asynchronous operation safely."""

    total_attempts = (
        max_retries + 1
    )

    errors: list[
        AgentError
    ] = []

    for attempt in range(
        1,
        total_attempts + 1,
    ):
        try:
            value = await asyncio.wait_for(
                operation(),
                timeout=timeout_seconds,
            )

            return ExecutionResult(
                succeeded=True,
                value=value,
                errors=errors,
                attempts=attempt,
            )

        except Exception as exception:
            error = classify_exception(
                exception=exception,
                stage=stage,
                tool_name=tool_name,
                attempt=attempt,
            )

            errors.append(
                error
            )

            is_last_attempt = (
                attempt >= total_attempts
            )

            if (
                not error.retryable
                or is_last_attempt
            ):
                return ExecutionResult(
                    succeeded=False,
                    value=None,
                    errors=errors,
                    attempts=attempt,
                )

            if runtime_config is not None:
                try:
                    await adispatch_custom_event(
                        "agent_retry",
                        {
                            "stage": stage,
                            "tool_name": tool_name,
                            "failed_attempt": attempt,
                            "next_attempt": attempt + 1,
                            "error_kind": error.kind.value,
                            "error_message": error.message,
                        },
                        config=runtime_config,
                    )
                except Exception:
                    # Retry telemetry is best-effort. A node may be
                    # called directly in a unit test, where no parent
                    # LangChain run exists for a custom event.
                    pass

            exponential_delay = (
                base_delay_seconds
                * (
                    2
                    ** (
                        attempt - 1
                    )
                )
            )

            bounded_delay = min(
                exponential_delay,
                max_delay_seconds,
            )

            jitter = random.uniform(
                0,
                bounded_delay * 0.25,
            )

            await asyncio.sleep(
                bounded_delay + jitter
            )

    return ExecutionResult(
        succeeded=False,
        value=None,
        errors=errors,
        attempts=total_attempts,
    )

async def execute_model_call(
    operation: Callable[
        [],
        Awaitable[T],
    ],
    config: RunnableConfig | None,
    stage: str,
    timeout_seconds: float | None = None,
    max_retries: int | None = None,
) -> ExecutionResult[T]:
    """Execute one model call with runtime policy."""

    settings = (
        ResearchConfig.from_runnable_config(
            config
        )
    )

    return await execute_with_retry(
        operation=operation,
        stage=stage,
        timeout_seconds=(
            timeout_seconds
            if timeout_seconds is not None
            else settings.model_timeout_seconds
        ),
        max_retries=(
            max_retries
            if max_retries is not None
            else settings.max_model_retries
        ),
        base_delay_seconds=(
            settings.retry_base_delay_seconds
        ),
        max_delay_seconds=(
            settings.retry_max_delay_seconds
        ),
        runtime_config=config,
    )


async def execute_tool_call(
    operation: Callable[
        [],
        Awaitable[T],
    ],
    config: RunnableConfig | None,
    stage: str,
    tool_name: str,
) -> ExecutionResult[T]:
    """Execute one tool call with runtime policy."""

    settings = (
        ResearchConfig.from_runnable_config(
            config
        )
    )

    return await execute_with_retry(
        operation=operation,
        stage=stage,
        tool_name=tool_name,
        timeout_seconds=(
            settings.tool_timeout_seconds
        ),
        max_retries=(
            settings.max_tool_retries
        ),
        base_delay_seconds=(
            settings.retry_base_delay_seconds
        ),
        max_delay_seconds=(
            settings.retry_max_delay_seconds
        ),
        runtime_config=config,
    )
