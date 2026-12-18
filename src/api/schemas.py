# HTTP请求和响应格式
"""HTTP request and response schemas for the research API."""

from datetime import datetime
from enum import Enum

from reliable_research.config import ResearchConfig
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    field_validator,
)


class TaskStatus(str, Enum):
    """Lifecycle status of one research task."""

    PENDING = "pending"
    RUNNING = "running"
    WAITING = "waiting"
    SUCCESS = "success"
    PARTIAL = "partial"
    FAILED = "failed"

#输入
class CreateResearchTaskRequest(BaseModel):
    """Request body used to create a research task."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    question: str = Field(
        min_length=1,
        max_length=10_000,
        description=(
            "The research question submitted "
            "by the user."
        ),
    )

    config: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Optional per-run research settings, "
            "such as search provider and iteration "
            "limits."
        ),
    )

    @field_validator("config")
    @classmethod
    def validate_runtime_settings(cls, value: dict[str, Any]) -> dict[str, Any]:
        settings = value.get("configurable", {})
        ResearchConfig.model_validate(settings)
        if any(key in settings for key in ("checkpoint_id", "checkpoint_ns")):
            raise ValueError("The service manages the checkpoint identity.")
        return value

#输出
class CreateResearchTaskResponse(BaseModel):
    """Response returned after task creation."""

    model_config = ConfigDict(
        extra="forbid",
    )

    task_id: str = Field(
        description=(
            "Stable identifier of the research task."
        ),
    )

    thread_id: str = Field(
        description=(
            "LangGraph thread identifier associated "
            "with this task."
        ),
    )

    status: TaskStatus
    #如果使用相同Idempotency-key再请求一次，则是
    #reused ：True
    reused: bool = Field(
        default=False,
        description=(
            "Whether an existing task was returned "
            "because the idempotency key had already "
            "been used."
        ),
    )


class SourceResponse(BaseModel):
    """One research source exposed by the API."""

    model_config = ConfigDict(
        extra="forbid",
    )

    source_id: str
    title: str
    url: HttpUrl
    provider: str
    snippet: str


class TaskErrorResponse(BaseModel):
    """Structured error exposed by the API."""

    model_config = ConfigDict(
        extra="forbid",
    )

    stage: str
    kind: str
    message: str
    retryable: bool

    tool_name: str | None = None

    attempt: int = Field(
        default=1,
        ge=1,
    )


class PendingInterruptResponse(BaseModel):
    """Information about a graph waiting for input."""

    model_config = ConfigDict(
        extra="forbid",
    )

    interrupt_id: str | None = Field(
        default=None,
        description=(
            "Identifier of the pending LangGraph "
            "interrupt."
        ),
    )

    interrupt_type: str = Field(
        description=(
            "Business type of the pending interrupt."
        ),
    )

    message: str = Field(
        description=(
            "Instruction displayed to the user."
        ),
    )

    payload: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Additional structured information needed "
            "to make the decision."
        ),
    )

    allowed_decisions: list[str] = Field(
        default_factory=list,
        description=(
            "Decisions accepted by the resume API."
        ),
    )

#查询任务
#返回任务状态、报告、来源、错误和等待中的interrupt
class ResearchTaskResponse(BaseModel):
    """Complete API representation of a research task."""

    model_config = ConfigDict(
        extra="forbid",
    )

    task_id: str
    thread_id: str
    idempotency_key: str
    question: str
    status: TaskStatus

    final_report: str | None = None

    sources: list[SourceResponse] = Field(
        default_factory=list,
    )

    errors: list[TaskErrorResponse] = Field(
        default_factory=list,
    )

    pending_interrupt: (
        PendingInterruptResponse | None
    ) = None

    created_at: datetime
    updated_at: datetime

#恢复任务
class ResumeResearchTaskRequest(BaseModel):
    """Input used to resume an interrupted graph."""

    model_config = ConfigDict(
        extra="forbid",
    )

    decision: Literal[
        "approve",
        "reject",
    ]

    interrupt_id: str | None = Field(
        default=None,
        description=(
            "Interrupt being answered. It can be used "
            "to reject stale approval requests."
        ),
    )

    payload: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Optional structured user input supplied "
            "when resuming the graph."
        ),
    )

#重试任务
class RetryResearchTaskRequest(BaseModel):
    """Input used to retry a failed research task."""

    model_config = ConfigDict(
        extra="forbid",
    )

    force_restart: bool = Field(
        default=False,
        description=(
            "When false, reconcile the checkpoint. "
            "Force restart is currently unsupported "
            "and returns HTTP 409."
        ),
    )


class TaskOperationResponse(BaseModel):
    """Response returned by resume or retry operations."""

    model_config = ConfigDict(
        extra="forbid",
    )

    task_id: str
    status: TaskStatus

    accepted: bool = Field(
        description=(
            "Whether the requested operation was "
            "accepted."
        ),
    )

    message: str