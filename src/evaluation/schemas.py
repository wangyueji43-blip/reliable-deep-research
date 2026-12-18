"""Data contracts shared by all evaluation layers."""

from datetime import (
    datetime,
)
from enum import (
    Enum,
)
from typing import (
    Any,
)

from pydantic import (
    BaseModel,
    Field,
)

from reliable_research.state import (
    RunStatus,
)


class Difficulty(str, Enum):
    """Difficulty assigned to one evaluation case."""

    BASIC = "basic"
    INTERMEDIATE = "intermediate"
    ADVANCED = "advanced"


class TraceEventType(str, Enum):
    """Kinds of observable agent execution events."""

    NODE = "node"
    MODEL = "model"
    TOOL = "tool"
    RETRY = "retry"
    ERROR = "error"
    CHECKPOINT = "checkpoint"


class EvaluationCase(BaseModel):
    """One fixed question in the evaluation dataset."""

    id: str = Field(
        min_length=1,
    )
    question: str = Field(
        min_length=1,
    )
    category: str = Field(
        min_length=1,
    )
    difficulty: Difficulty
    evaluation_focus: list[str] = Field(
        min_length=1,
    )
    expected_concepts: list[str] = Field(
        min_length=1,
    )
    preferred_source_types: list[str] = Field(
        min_length=1,
    )


class EvaluationSource(BaseModel):
    """Checkpoint-safe source stored in an eval result."""

    source_id: str
    title: str
    url: str
    provider: str
    snippet: str = ""


class EvaluationError(BaseModel):
    """Serialized agent error stored in an eval result."""

    kind: str
    message: str
    stage: str
    retryable: bool
    tool_name: str | None = None
    attempt: int = 1


class TokenUsage(BaseModel):
    """Aggregated model token and cost information."""

    input_tokens: int = Field(
        default=0,
        ge=0,
    )
    output_tokens: int = Field(
        default=0,
        ge=0,
    )
    total_tokens: int = Field(
        default=0,
        ge=0,
    )
    estimated_cost_usd: float | None = Field(
        default=None,
        ge=0,
    )


class TraceEvent(BaseModel):
    """One normalized event from an agent trajectory."""

    event_type: TraceEventType
    name: str = Field(
        min_length=1,
    )
    timestamp: datetime
    status: str | None = None
    duration_seconds: float | None = Field(
        default=None,
        ge=0,
    )
    attempt: int | None = Field(
        default=None,
        ge=1,
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
    )


class ObjectiveMetrics(BaseModel):
    """Metrics computed without an LLM judge."""

    run_status: RunStatus
    report_generated: bool
    duration_seconds: float = Field(
        ge=0,
    )
    report_char_count: int = Field(
        ge=0,
    )
    source_count: int = Field(
        ge=0,
    )
    unique_source_count: int = Field(
        ge=0,
    )
    duplicate_source_count: int = Field(
        ge=0,
    )
    valid_source_url_count: int = Field(
        ge=0,
    )
    citation_count: int = Field(
        ge=0,
    )
    citation_check_failed: bool = False
    invalid_citation_count: int = Field(default=0, ge=0)
    cited_source_count: int = Field(
        ge=0,
    )
    error_count: int = Field(
        ge=0,
    )
    retryable_error_count: int = Field(
        ge=0,
    )


class HardGateResult(BaseModel):
    """Non-negotiable requirements for a valid run."""

    passed: bool
    issues: list[str] = Field(
        default_factory=list,
    )


class TrajectoryMetrics(BaseModel):
    """Metrics derived from graph and tool events."""

    node_execution_count: int = Field(
        default=0,
        ge=0,
    )
    model_call_count: int = Field(
        default=0,
        ge=0,
    )
    tool_call_count: int = Field(
        default=0,
        ge=0,
    )
    retry_count: int = Field(
        default=0,
        ge=0,
    )
    failed_operation_count: int = Field(
        default=0,
        ge=0,
    )
    unique_tool_names: list[str] = Field(
        default_factory=list,
    )
    token_usage: TokenUsage = Field(
        default_factory=TokenUsage,
    )


class QualityScores(BaseModel):
    """Shared five-dimensional report-quality rubric."""

    completeness: int = Field(
        ge=1,
        le=5,
    )
    groundedness: int = Field(
        ge=1,
        le=5,
    )
    citation_correctness: int = Field(
        ge=1,
        le=5,
    )
    coherence: int = Field(
        ge=1,
        le=5,
    )
    instruction_following: int = Field(
        ge=1,
        le=5,
    )


class JudgeEvaluation(QualityScores):
    """Structured output produced by an LLM judge."""

    judge_model: str = Field(
        min_length=1,
    )
    passed_hard_gates: bool
    critical_issues: list[str] = Field(
        default_factory=list,
    )
    explanation: str = Field(
        min_length=1,
    )
    duration_seconds: float = Field(
        default=0,
        ge=0,
    )
    token_usage: TokenUsage = Field(
        default_factory=TokenUsage,
    )


class HumanEvaluation(QualityScores):
    """One blind human review used for calibration."""

    reviewer_id: str = Field(
        min_length=1,
    )
    passed_hard_gates: bool
    critical_issues: list[str] = Field(
        default_factory=list,
    )
    notes: str = ""


class EvaluationRecord(BaseModel):
    """Complete result for one case and one run."""

    case: EvaluationCase
    agent_variant: str = Field(
        default="reliable",
        min_length=1,
    )
    run_number: int = Field(
        ge=1,
    )
    agent_model: str = Field(
        min_length=1,
    )
    started_at: datetime
    finished_at: datetime
    final_report: str | None = None
    sources: list[EvaluationSource] = Field(
        default_factory=list,
    )
    errors: list[EvaluationError] = Field(
        default_factory=list,
    )
    objective: ObjectiveMetrics
    trajectory: TrajectoryMetrics
    trace_events: list[TraceEvent] = Field(
        default_factory=list,
    )
    judge: JudgeEvaluation | None = None
    human_reviews: list[HumanEvaluation] = Field(
        default_factory=list,
    )
