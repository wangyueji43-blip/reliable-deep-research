"""State definitions for the research agent."""

import operator
from enum import Enum
from typing import Annotated
from typing import Literal, TypedDict
from langgraph.graph import MessagesState
from pydantic import (
    BaseModel, 
    Field, 
    AnyHttpUrl,
    field_serializer,
)
# 同时继承 str：
# class RunStatus(str, Enum):
# 枚举值更容易：
# - 序列化成 JSON；
# - 写入 Checkpoint；
# - 通过 API 返回；
# - 与字符串配置交互。
#运行状态
class RunStatus(str, Enum):
    """Overall status of a research run."""

    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    #如果划分为3个研究任务，A、B、C
    #但是最后只有2个成功了，1个失败
    #不能简单认为是成功或者失败
    PARTIAL = "partial"
    FAILED = "failed"
#数据源格式
class Source(BaseModel):
    """A source collected by a research tool."""

    source_id: str = Field(
        description=(
            "Stable identifier used to "
            "deduplicate sources."
        )
    )

    title: str = Field(
        min_length=1,
        description=(
            "Human-readable title "
            "of the source."
        )
    )

    url: AnyHttpUrl = Field(
        description=(
            "HTTP or HTTPS URL "
            "of the source."
        )
    )

    snippet: str = Field(
        description=(
            "Relevant source content "
            "retained as evidence."
        )
    )

    provider: str = Field(
        description=(
            "Tool or provider that "
            "retrieved the source."
        )
    )

    @field_serializer(
        "url"
    )
    def serialize_url(
        self,
        value: AnyHttpUrl,
    ) -> str:
        """Serialize URLs as checkpoint-safe strings."""

        return str(value)


class Evidence(BaseModel):
    """One bounded evidence item derived from a source."""

    evidence_id: str = Field(
        min_length=1,
        description=(
            "Stable identifier used to deduplicate "
            "one evidence item."
        ),
    )

    source_id: str = Field(
        min_length=1,
        description=(
            "Identifier of the Source from which "
            "this evidence was derived."
        ),
    )

    research_task: str = Field(
        min_length=1,
        description=(
            "Research task or sub-question that "
            "this evidence helps answer."
        ),
    )

    query: str = Field(
        min_length=1,
        description=(
            "Search query that retrieved the source."
        ),
    )

    excerpt: str = Field(
        min_length=1,
        description=(
            "Bounded, coherent source text retained "
            "for downstream model context."
        ),
    )

    relevance_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description=(
            "Deterministic relevance estimate for "
            "the research task."
        ),
    )

    authority_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description=(
            "Deterministic authority estimate for "
            "the source."
        ),
    )

    @property
    def selection_score(self) -> float:
        """Return the score used for bounded selection."""

        return (
            self.relevance_score * 0.7
            + self.authority_score * 0.3
        )


def evidence_reducer(
    current: list[Evidence],
    updates: list[Evidence],
) -> list[Evidence]:
    """Merge evidence by ID and keep its strongest version."""

    merged: list[Evidence] = []
    positions: dict[str, int] = {}

    for item in [*current, *updates]:
        position = positions.get(item.evidence_id)

        if position is None:
            positions[item.evidence_id] = len(merged)
            merged.append(item)
            continue

        if (
            item.selection_score
            > merged[position].selection_score
        ):
            merged[position] = item

    return merged

#错误类型
class ErrorKind(str, Enum):
    """Categories of errors handled by the research agent."""

    TIMEOUT = "timeout"
    RATE_LIMIT = "rate_limit"
    AUTH = "auth"
    INVALID_INPUT = "invalid_input"
    UNKNOWN_TOOL = "unknown_tool"
    TOKEN_LIMIT = "token_limit"
    INTERNAL = "internal"
    CONNECTION = "connection"

class AgentError(BaseModel):
    """A structured error recorded during graph execution."""
    #给程序看
    kind: ErrorKind
    #给开发者看
    message: str = Field(
        min_length=1,
        description="Human-readable explanation of the error."
    )
    #错误阶段
    stage: str = Field(
        min_length=1,
        description="Graph stage in which the error occurred."
    )
    #重试是否能成功
    retryable: bool = Field(
        description="Whether retrying the same operation may succeed."
    )
    #可以为None，因为错误不一定来自于工具调用
    tool_name: str | None = Field(
        default=None,
        description="Name of the failed tool, when applicable."
    )
    #重试次数
    attempt: int = Field(
        default=1,
        ge=1,
        description="Execution attempt on which the error occurred."
    )
# 1. 定义单条搜索任务
class SearchQuery(BaseModel):
    """One planned web search query."""

    query: str = Field(
        description=(
            "A focused query to send to the "
            "web search provider."
        )
    )

    rationale: str = Field(
        description=(
            "Why this query is needed for "
            "the research task."
        )
    )
# query
#   真正发送给 Tavily

# rationale
#   记录为什么要搜索这个问题

class ResearchPlan(BaseModel):
    """Structured plan produced by the planner model."""

    research_brief: str = Field(
        description=(
            "A precise and self-contained "
            "description of the research task."
        )
    )

    search_queries: list[SearchQuery] = Field(
        min_length=1,
        max_length=5,
        description=(
            "Focused and complementary web "
            "search queries needed to complete "
            "the research task."
        ),
    )
#e.g.
"""
ResearchPlan(
    research_brief=(
        "研究 LangGraph 中 State、Node 和 "
        "Reducer 的定义、职责、状态更新方式，"
        "以及三者在 StateGraph 中如何协作。"
    ),
    search_queries=[
        SearchQuery(
            query=(
                "LangGraph StateGraph State "
                "official documentation"
            ),
            rationale="查找 State 的官方定义",
        ),
        SearchQuery(
            query=(
                "LangGraph reducers "
                "official documentation"
            ),
            rationale="查找 Reducer 的更新规则",
        ),
        SearchQuery(
            query=(
                "LangGraph nodes state updates "
                "official documentation"
            ),
            rationale="理解 Node 如何返回状态更新",
        ),
    ],
)"""
#ResearchInputState 外部调用者需要传入什么
class RoutedResearchPlan(ResearchPlan):
    """Choose a workflow while creating the brief, without an extra model call."""

    research_route: Literal["quick", "deep"]


class ResearchInputState(MessagesState):
    """Public input accepted by the research graph."""

# ResearchState Graph 内部所有节点共享什么
class ResearchState(MessagesState):
    """Internal state shared by research graph nodes."""

    research_brief: str
    research_route: Literal["quick", "deep"]

    search_queries: list[SearchQuery]
    sources: Annotated[
        list[Source],
        operator.add,
    ]

    evidence: Annotated[
        list[Evidence],
        evidence_reducer,
    ]

    errors: Annotated[
        list[AgentError],
        operator.add,
    ]
    
    run_status: RunStatus

    final_report: str | None

    research_results: Annotated[
        list[str],
        operator.add,
    ]

    raw_notes: Annotated[
        list[str],
        operator.add,
    ]

    run_started_at_epoch: float

# ResearchOutputState Graph 最终向外返回什么
# class ResearchOutputState(BaseModel):
#     """Public output returned by the research graph."""

#     run_status: RunStatus

#     final_report: str | None

#     sources: list[Source] = Field(
#         default_factory=list
#     )

#     errors: list[AgentError] = Field(
#         default_factory=list
#     )
class ResearchOutputState(BaseModel):
    """Public output returned by the research graph."""

    run_status: RunStatus = (
        RunStatus.PENDING
    )

    final_report: str | None = None

    sources: list[Source] = Field(
        default_factory=list,
    )

    errors: list[AgentError] = Field(
        default_factory=list,
    )
class ResearcherInputState(TypedDict):
    """Input provided to one researcher subgraph."""

    research_task: str

class ResearcherState(MessagesState):
    """Internal state used by one researcher."""

    research_task: str

    sources: Annotated[
        list[Source],
        operator.add,
    ]

    evidence: Annotated[
        list[Evidence],
        evidence_reducer,
    ]

    raw_notes: Annotated[
        list[str],
        operator.add,
    ]

    compressed_research: str

    errors: Annotated[
        list[AgentError],
        operator.add,
    ]

    iteration_count: int

    run_status: RunStatus

class ResearcherOutputState(BaseModel):
    """Output returned by one researcher subgraph."""

    compressed_research: str = ""

    sources: list[Source] = Field(
        default_factory=list,
    )

    evidence: list[Evidence] = Field(
        default_factory=list,
    )

    raw_notes: list[str] = Field(
        default_factory=list,
    )

    errors: list[AgentError] = Field(
        default_factory=list,
    )

    run_status: RunStatus = (
        RunStatus.PENDING
    )
# ResearcherInputState
#     research_task
#           ↓
# ResearcherState
#     research_task
#     messages
#     sources
#     raw_notes
#     compressed_research
#     errors
#     iteration_count
#     run_status
#           ↓
# ResearcherOutputState
#     compressed_research
#     sources
#     raw_notes
#     errors
#     run_status

# Supervisor 的委派决策
class ConductResearch(BaseModel):
    """Delegate one focused task to a researcher."""

    research_task: str = Field(
        min_length=1,
        description=(
            "A focused and self-contained task "
            "for one researcher."
        ),
    )
# 2. Supervisor 的完成决策
class SupervisorComplete(BaseModel):
    """Signal that delegated research is complete."""

    reason: str = Field(
        min_length=1,
        description=(
            "Why the collected research is "
            "sufficient for the final report."
        ),
    )

# 3. Supervisor 输入 State
class SupervisorInputState(TypedDict):
    """Input provided to the supervisor subgraph."""

    research_brief: str

    run_started_at_epoch: float

# 4. Supervisor 内部 State
class SupervisorState(MessagesState):
    """Internal state used by the supervisor."""

    research_brief: str

    research_results: Annotated[
        list[str],
        operator.add,
    ]

    sources: Annotated[
        list[Source],
        operator.add,
    ]

    evidence: Annotated[
        list[Evidence],
        evidence_reducer,
    ]

    raw_notes: Annotated[
        list[str],
        operator.add,
    ]

    errors: Annotated[
        list[AgentError],
        operator.add,
    ]

    iteration_count: int

    run_status: RunStatus

    run_started_at_epoch: float

    budget_exhausted: bool
# 5. Supervisor 输出 State
class SupervisorOutputState(BaseModel):
    """Output returned by the supervisor subgraph."""

    research_results: list[str] = Field(
        default_factory=list,
    )

    sources: list[Source] = Field(
        default_factory=list,
    )

    evidence: list[Evidence] = Field(
        default_factory=list,
    )

    raw_notes: list[str] = Field(
        default_factory=list,
    )

    errors: list[AgentError] = Field(
        default_factory=list,
    )

    run_status: RunStatus = (
        RunStatus.PENDING
    )
