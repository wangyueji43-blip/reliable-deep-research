#  幂等判断、Graph调用、状态更新
"""Application service for research tasks."""

from collections.abc import Mapping
from typing import Any

from langchain_core.messages import HumanMessage
from langsmith import trace
from langgraph.types import Command

from api.repository import (
    IdempotencyConflictError,
    ResearchTaskNotFoundError,
    ResearchTaskRecord,
    ResearchTaskRepository,
)
from api.schemas import (
    CreateResearchTaskRequest,
    CreateResearchTaskResponse,
    PendingInterruptResponse,
    ResearchTaskResponse,
    ResumeResearchTaskRequest,
    RetryResearchTaskRequest,
    SourceResponse,
    TaskErrorResponse,
    TaskOperationResponse,
    TaskStatus,
)
from reliable_research.state import RunStatus


class InvalidTaskOperationError(ValueError):
    """Raised when the requested transition is invalid."""


class ResearchTaskService:
    """Coordinate API tasks and the research graph."""

    def __init__(
        self,
        *,
        repository: ResearchTaskRepository,
        graph: Any,
    ) -> None:
        self._repository = repository
        self._graph = graph

    async def create_task(
        self,
        *,
        request: CreateResearchTaskRequest,
        idempotency_key: str,
    ) -> CreateResearchTaskResponse:
        """Create a task without executing it yet."""

        normalized_key = idempotency_key.strip()

        if not normalized_key:
            raise ValueError(
                "Idempotency-Key must not be empty."
            )

        task, created = (
            await self._repository.create_or_get(
                idempotency_key=normalized_key,
                question=request.question.strip(),
                run_config=request.config,
            )
        )

        return CreateResearchTaskResponse(
            task_id=task.task_id,
            thread_id=task.thread_id,
            status=task.status,
            reused=not created,
        )

    async def get_task(
        self,
        task_id: str,
    ) -> ResearchTaskResponse:
        """Return the current API task representation."""

        task = await self._repository.get_by_id(
            task_id
        )

        return self._to_response(task)

    async def run_task(
        self,
        task_id: str,
        *,
        continue_from_checkpoint: bool = False,
        parent_trace_headers: (
            Mapping[str, str] | None
        ) = None,
    ) -> ResearchTaskResponse:
        """Trace, claim, and execute a pending task."""

        async with trace(
            name="worker.run_research_task",
            run_type="chain",
            inputs={
                "task_id": task_id,
                "continue_from_checkpoint": (
                    continue_from_checkpoint
                ),
            },
            parent=parent_trace_headers,
            tags=[
                "task-worker",
                "deep-research",
            ],
            metadata={
                "task_id": task_id,
            },
        ) as worker_run:
            result = await self._run_claimed_task(
                task_id,
                continue_from_checkpoint=(
                    continue_from_checkpoint
                ),
            )

            worker_run.end(
                outputs={
                    "task_id": result.task_id,
                    "status": result.status.value,
                },
                metadata={
                    "task.status": (
                        result.status.value
                    ),
                },
            )

            return result

    async def _run_claimed_task(
        self,
        task_id: str,
        *,
        continue_from_checkpoint: bool,
    ) -> ResearchTaskResponse:
        """Claim and execute a pending task."""

        claimed_task = (
            await self._repository.claim_for_execution(
                task_id
            )
        )

        if claimed_task is None:
            current_task = (
                await self._repository.get_by_id(
                    task_id
                )
            )

            return self._to_response(current_task)

        return await self._execute_graph(
            task=claimed_task,
            graph_input={"messages": [HumanMessage(content=claimed_task.question)]},
            continue_from_checkpoint=continue_from_checkpoint,
        )

    async def resume_task(
        self,
        *,
        task_id: str,
        request: ResumeResearchTaskRequest,
    ) -> TaskOperationResponse:
        """Resume one task waiting at an interrupt."""

        claimed_task = (
            await self._repository.claim_for_resume(
                task_id=task_id,
                interrupt_id=request.interrupt_id,
            )
        )

        if claimed_task is None:
            current_task = (
                await self._repository.get_by_id(
                    task_id
                )
            )

            return TaskOperationResponse(
                task_id=current_task.task_id,
                status=current_task.status,
                accepted=False,
                message=(
                    "The task is no longer waiting "
                    "for this interrupt."
                ),
            )

        resume_value: Any = request.decision

        if request.payload:
            resume_value = {
                "decision": request.decision,
                "payload": request.payload,
            }

        result = await self._execute_graph(
            task=claimed_task,
            graph_input=Command(resume=resume_value),
        )

        return TaskOperationResponse(
            task_id=result.task_id,
            status=result.status,
            accepted=True,
            message=(
                "The resume request was accepted."
            ),
        )

    async def retry_task(
        self,
        *,
        task_id: str,
        request: RetryResearchTaskRequest,
    ) -> TaskOperationResponse:
        """Retry a failed research task."""

        current_task = (
            await self._repository.get_by_id(
                task_id
            )
        )

        if current_task.status != TaskStatus.FAILED:
            return TaskOperationResponse(
                task_id=current_task.task_id,
                status=current_task.status,
                accepted=False,
                message=(
                    "Only failed tasks can be retried."
                ),
            )

        if request.force_restart:
            return TaskOperationResponse(
                task_id=current_task.task_id,
                status=current_task.status,
                accepted=False,
                message=(
                    "Force restart requires a new "
                    "thread and will be implemented "
                    "separately."
                ),
            )

        claimed_task = await self._repository.claim_for_retry(
            task_id, current_task.updated_at
        )
        if claimed_task is None:
            latest_task = (
                await self._repository.get_by_id(
                    task_id
                )
            )

            return TaskOperationResponse(
                task_id=latest_task.task_id,
                status=latest_task.status,
                accepted=False,
                message=(
                    "The task was already claimed "
                    "or is no longer retryable."
                ),
            )

        result = await self._execute_graph(
            task=claimed_task,
            graph_input={"messages": [HumanMessage(content=claimed_task.question)]},
            continue_from_checkpoint=True,
        )

        return TaskOperationResponse(
            task_id=result.task_id,
            status=result.status,
            accepted=True,
            message=(
                "The retry request was accepted."
            ),
        )

    async def _execute_graph(
        self,
        *,
        task: ResearchTaskRecord,
        graph_input: Any,
        continue_from_checkpoint: bool = False,
    ) -> ResearchTaskResponse:
        """Execute or resume the graph and persist status."""

        stage = "graph_config"
        try:
            config = self._build_graph_config(task)
            snapshot = None
            if continue_from_checkpoint:
                stage = "checkpoint_read"
                checkpoint = await self._graph.aget_state(config)
                # A task-table write can fail after the graph has committed.
                # Reconcile the saved outcome without repeating model calls.
                if checkpoint.interrupts:
                    snapshot = checkpoint
                elif checkpoint.next:
                    graph_input = None
                elif self._has_saved_report(checkpoint.values):
                    snapshot = checkpoint

            if snapshot is None:
                stage = "graph_execution"
                await self._graph.ainvoke(
                    graph_input,
                    config=config,
                    durability="sync",
                )
                stage = "checkpoint_read"
                snapshot = await self._graph.aget_state(config)

            stage = "task_result_write"
            if snapshot.interrupts:
                interrupt_data = (
                    self._serialize_interrupt(
                        snapshot.interrupts[0]
                    )
                )

                waiting_task = (
                    await self._repository.mark_waiting(
                        task_id=task.task_id,
                        pending_interrupt=(
                            interrupt_data
                        ),
                    )
                )

                return self._to_response(
                    waiting_task
                )

            values = snapshot.values

            run_status = RunStatus(
                values.get(
                    "run_status",
                    RunStatus.FAILED,
                )
            )

            api_status = self._map_run_status(
                run_status
            )

            sources = self._serialize_items(
                values.get("sources", [])
            )

            errors = self._serialize_items(
                values.get("errors", [])
            )

            final_report = (
                values.get("final_report")
                or ""
            )

            if self._has_saved_report(values):
                finished_task = (
                    await self._repository.mark_finished(
                        task_id=task.task_id,
                        status=api_status,
                        final_report=final_report,
                        sources=sources,
                        errors=errors,
                    )
                )

                return self._to_response(
                    finished_task
                )

            failed_task = (
                await self._repository.mark_failed(
                    task_id=task.task_id,
                    errors=errors
                    or [
                        {
                            "stage": (
                                "graph_execution"
                            ),
                            "kind": "internal",
                            "message": (
                                "The graph ended "
                                "without a usable "
                                "research result."
                            ),
                            "retryable": True,
                        }
                    ],
                )
            )

            return self._to_response(
                failed_task
            )

        except Exception as exc:
            failed_task = await self._repository.mark_failed(
                task_id=task.task_id,
                errors=[{
                    "stage": stage,
                    "kind": "internal",
                    "message": f"{type(exc).__name__}: {exc}",
                    "retryable": stage != "graph_config",
                }],
            )

            return self._to_response(
                failed_task
            )

    @staticmethod
    def _has_saved_report(values: Mapping[str, Any]) -> bool:
        report = values.get("final_report")
        return (
            values.get("run_status") in (RunStatus.SUCCESS, RunStatus.PARTIAL)
            and isinstance(report, str)
            and bool(report.strip())
        )

    @staticmethod
    def _build_graph_config(
        task: ResearchTaskRecord,
    ) -> dict[str, Any]:
        """Build RunnableConfig with a stable thread ID."""

        graph_config = dict(
            task.run_config
        )

        configurable = dict(
            graph_config.get(
                "configurable",
                {},
            )
        )

        configurable["thread_id"] = (
            task.thread_id
        )

        graph_config["configurable"] = (
            configurable
        )

        graph_config["run_name"] = (
            "reliable_research_graph"
        )

        tags = list(
            graph_config.get("tags", [])
        )

        for tag in (
            "langgraph",
            "deep-research",
        ):
            if tag not in tags:
                tags.append(tag)

        graph_config["tags"] = tags

        metadata = dict(
            graph_config.get("metadata", {})
        )

        metadata.update(
            {
                "task_id": task.task_id,
                "thread_id": task.thread_id,
            }
        )

        graph_config["metadata"] = metadata

        return graph_config

    @staticmethod
    def _serialize_items(
        items: list[Any],
    ) -> list[dict[str, Any]]:
        """Serialize Pydantic models or dictionaries."""

        serialized: list[
            dict[str, Any]
        ] = []

        for item in items:
            if hasattr(item, "model_dump"):
                serialized.append(
                    item.model_dump(
                        mode="json"
                    )
                )
                continue

            if isinstance(item, dict):
                serialized.append(item)
                continue

            serialized.append(
                {
                    "value": str(item),
                }
            )

        return serialized

    @staticmethod
    def _serialize_interrupt(
        interrupt: Any,
    ) -> dict[str, Any]:
        """Convert a LangGraph Interrupt to JSON data."""

        value = interrupt.value

        if isinstance(value, dict):
            interrupt_type = str(
                value.get(
                    "type",
                    "unknown",
                )
            )

            message = str(
                value.get(
                    "message",
                    "User input is required.",
                )
            )

            allowed_decisions = list(
                value.get(
                    "allowed_decisions",
                    [],
                )
            )

            payload = dict(value)

        else:
            interrupt_type = "unknown"
            message = str(value)
            allowed_decisions = []
            payload = {
                "value": value,
            }

        return {
            "interrupt_id": getattr(
                interrupt,
                "id",
                None,
            ),
            "interrupt_type": (
                interrupt_type
            ),
            "message": message,
            "payload": payload,
            "allowed_decisions": (
                allowed_decisions
            ),
        }

    @staticmethod
    def _map_run_status(
        run_status: RunStatus,
    ) -> TaskStatus:
        """Map graph status to API task status."""

        mapping = {
            RunStatus.PENDING: (
                TaskStatus.PENDING
            ),
            RunStatus.RUNNING: (
                TaskStatus.RUNNING
            ),
            RunStatus.SUCCESS: (
                TaskStatus.SUCCESS
            ),
            RunStatus.PARTIAL: (
                TaskStatus.PARTIAL
            ),
            RunStatus.FAILED: (
                TaskStatus.FAILED
            ),
        }

        return mapping[run_status]

    @staticmethod
    def _to_response(
        task: ResearchTaskRecord,
    ) -> ResearchTaskResponse:
        """Convert an internal record to API output."""

        pending_interrupt = None

        if task.pending_interrupt is not None:
            pending_interrupt = (
                PendingInterruptResponse.model_validate(
                    task.pending_interrupt
                )
            )

        return ResearchTaskResponse(
            task_id=task.task_id,
            thread_id=task.thread_id,
            idempotency_key=(
                task.idempotency_key
            ),
            question=task.question,
            status=task.status,
            final_report=task.final_report,
            sources=[
                SourceResponse.model_validate(
                    source
                )
                for source in task.sources
            ],
            errors=[
                TaskErrorResponse.model_validate(
                    error
                )
                for error in task.errors
            ],
            pending_interrupt=(
                pending_interrupt
            ),
            created_at=task.created_at,
            updated_at=task.updated_at,
        )
