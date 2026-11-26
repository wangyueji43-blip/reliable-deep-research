"""LangChain callback collector for evaluation traces."""

from datetime import (
    datetime,
    timezone,
)
from time import (
    perf_counter,
)
from typing import (
    Any,
)
from uuid import (
    UUID,
)

from langchain_core.callbacks import (
    AsyncCallbackHandler,
)

from evaluation.schemas import (
    TraceEvent,
    TraceEventType,
)


def utc_now() -> datetime:
    """Return one timezone-aware UTC timestamp."""

    return datetime.now(
        timezone.utc
    )


def serialized_name(
    serialized: dict[str, Any] | None,
    fallback: str,
) -> str:
    """Extract a readable Runnable name."""

    if not serialized:
        return fallback

    name = serialized.get("name")

    if isinstance(name, str) and name:
        return name

    identifier = serialized.get("id")

    if isinstance(identifier, list) and identifier:
        return str(identifier[-1])

    return fallback


def extract_token_usage(
    response: Any,
) -> dict[str, int]:
    """Extract token usage across provider response shapes."""

    input_tokens = 0
    output_tokens = 0

    for generations in getattr(
        response,
        "generations",
        [],
    ):
        for generation in generations:
            message = getattr(
                generation,
                "message",
                None,
            )

            usage = getattr(
                message,
                "usage_metadata",
                None,
            ) or {}

            input_tokens += int(
                usage.get(
                    "input_tokens",
                    0,
                )
            )
            output_tokens += int(
                usage.get(
                    "output_tokens",
                    0,
                )
            )

    if input_tokens == 0 and output_tokens == 0:
        llm_output = getattr(
            response,
            "llm_output",
            None,
        ) or {}

        usage = (
            llm_output.get("token_usage")
            or llm_output.get("usage")
            or {}
        )

        input_tokens = int(
            usage.get(
                "prompt_tokens",
                usage.get("input_tokens", 0),
            )
        )
        output_tokens = int(
            usage.get(
                "completion_tokens",
                usage.get("output_tokens", 0),
            )
        )

    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }


class EvaluationTraceCollector(
    AsyncCallbackHandler
):
    """Collect model, tool, and retry events in memory."""

    def __init__(self) -> None:
        self.events: list[TraceEvent] = []
        self._starts: dict[
            UUID,
            tuple[
                TraceEventType,
                str,
                float,
            ],
        ] = {}

    def add_node_event(
        self,
        name: str,
        status: str | None,
        namespace: tuple[str, ...],
    ) -> None:
        """Record one completed LangGraph node."""

        self.events.append(
            TraceEvent(
                event_type=TraceEventType.NODE,
                name=name,
                timestamp=utc_now(),
                status=status,
                metadata={
                    "namespace": list(namespace),
                },
            )
        )

    async def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        name = serialized_name(
            serialized,
            "chat_model",
        )
        self._starts[run_id] = (
            TraceEventType.MODEL,
            name,
            perf_counter(),
        )

    async def on_llm_end(
        self,
        response: Any,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        self._finish(
            run_id=run_id,
            status="success",
            metadata=extract_token_usage(
                response
            ),
        )

    async def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        self._finish(
            run_id=run_id,
            status="error",
            metadata={
                "error": (
                    f"{type(error).__name__}: "
                    f"{error}"
                ),
            },
        )

    async def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        name = serialized_name(
            serialized,
            "tool",
        )
        self._starts[run_id] = (
            TraceEventType.TOOL,
            name,
            perf_counter(),
        )

    async def on_tool_end(
        self,
        output: Any,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        self._finish(
            run_id=run_id,
            status="success",
        )

    async def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        self._finish(
            run_id=run_id,
            status="error",
            metadata={
                "error": (
                    f"{type(error).__name__}: "
                    f"{error}"
                ),
            },
        )

    async def on_custom_event(
        self,
        name: str,
        data: Any,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        if name != "agent_retry":
            return

        event_data = (
            data
            if isinstance(data, dict)
            else {
                "data": str(data),
            }
        )

        self.events.append(
            TraceEvent(
                event_type=TraceEventType.RETRY,
                name=str(
                    event_data.get(
                        "tool_name"
                    )
                    or event_data.get(
                        "stage",
                        "unknown_operation",
                    )
                ),
                timestamp=utc_now(),
                status="retrying",
                attempt=event_data.get(
                    "next_attempt"
                ),
                metadata=event_data,
            )
        )

    def _finish(
        self,
        run_id: UUID,
        status: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        start = self._starts.pop(
            run_id,
            None,
        )

        if start is None:
            return

        event_type, name, started_at = start

        self.events.append(
            TraceEvent(
                event_type=event_type,
                name=name,
                timestamp=utc_now(),
                status=status,
                duration_seconds=(
                    perf_counter()
                    - started_at
                ),
                metadata=metadata or {},
            )
        )
