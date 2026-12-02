"""Supervisor agent nodes and subgraph."""

from typing import Any

import asyncio
import json
from time import time
from typing import (
    Any,
    Literal,
)

from langchain_core.runnables import (
    RunnableConfig,
)

from reliable_research.error_handling import (
    classify_exception,
    execute_model_call,
    execute_tool_call,
)

from reliable_research.context_management import (
    build_balanced_text_context,
    select_task_and_latest_exchange,
)
from reliable_research.config import (
    ResearchConfig,
)

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from langgraph.graph import (
    END,
    START,
    StateGraph,
)

from reliable_research.state import (
    AgentError,
    ConductResearch,
    ErrorKind,
    RunStatus,
    SupervisorComplete,
    SupervisorInputState,
    SupervisorOutputState,
    SupervisorState,
)

from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
)

from reliable_research.model import (
    get_supervisor_model,
)
from reliable_research.state import (
    AgentError,
    ConductResearch,
    ErrorKind,
    RunStatus,
    SupervisorComplete,
    SupervisorState,
)
from reliable_research.tools import (
    think_tool,
)

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from reliable_research.researcher import (
    researcher_subgraph,
)

# MAX_SUPERVISOR_ITERATIONS = 3
# MAX_CONCURRENT_RESEARCHERS = 2
MAX_SUPERVISOR_ITERATIONS = 2
MAX_CONCURRENT_RESEARCHERS = 1
#初始化，子图边界
def initialize_supervisor(
    state: SupervisorState,
) -> dict[str, Any]:
    """Initialize the supervisor task."""

    research_brief = state.get(
        "research_brief",
        "",
    )

    if not research_brief.strip():
        return {
            "run_status": RunStatus.FAILED,
            "errors": [
                AgentError(
                    kind=ErrorKind.INVALID_INPUT,
                    message=(
                        "Research brief must not "
                        "be empty."
                    ),
                    stage="initialize_supervisor",
                    retryable=False,
                )
            ],
        }

    return {
        "messages": [
            HumanMessage(
                content=research_brief.strip(),
            )
        ],
        "iteration_count": 0,
        "budget_exhausted": False,
        "run_status": RunStatus.RUNNING,
    }
# 4. 实现 Supervisor Model Node
async def supervisor_model_node(
    state: SupervisorState,
    config: RunnableConfig,
) -> dict[str, Any]:
    """Let the supervisor decide the next action."""

    messages = state.get(
        "messages",
        [],
    )

    iteration_count = state.get(
        "iteration_count",
        0,
    )

    settings = (
        ResearchConfig.from_runnable_config(
            config
        )
    )

    supervisor_tools = [
        ConductResearch,
        SupervisorComplete,
        think_tool,
    ]

    system_prompt = (
        "You are a research supervisor. "
        "Your job is to break a research brief into "
        "focused tasks and delegate them to web "
        "researchers. Use ConductResearch to assign "
        "a self-contained task to one researcher. "
        "You may create at most "
        f"{MAX_CONCURRENT_RESEARCHERS} researcher "
        "tasks in one response. Use think_tool to reflect "
        "on evidence gaps. After researcher results "
        "are returned, inspect them and decide "
        "whether more research is necessary. "
        "Call SupervisorComplete only when the "
        "available evidence is sufficient for a "
        "final report. Avoid redundant researcher "
        "tasks."
    )

    model_messages = (
        select_task_and_latest_exchange(
            messages
        )
    )

    research_context = (
        build_balanced_text_context(
            items=state.get(
                "research_results",
                [],
            ),
            max_chars=(
                settings.max_supervisor_context_chars
            ),
        )
    )

    if research_context:
        model_messages.append(
            HumanMessage(
                content=(
                    "Accumulated results from all "
                    "completed researchers follow. "
                    "Use them to identify remaining "
                    "evidence gaps and decide whether "
                    "more research is required.\n\n"
                    f"{research_context}"
                )
            )
        )

    execution = await execute_model_call(
        operation=lambda: (
            get_supervisor_model()
            .bind_tools(
                supervisor_tools
            )
            .ainvoke(
            [
                SystemMessage(
                    content=system_prompt,
                ),
                *model_messages,
            ],
            config=config,
            )
        ),
        config=config,
        stage="supervisor_model",
    )

    if (
        not execution.succeeded
        or execution.value is None
    ):
        return {
            "run_status": RunStatus.FAILED,
            "errors": execution.errors,
        }

    response = execution.value

    print(
        "Supervisor tool calls:",
        [
            tool_call["name"]
            for tool_call in response.tool_calls
        ],
        flush=True,
    )

    return {
        "messages": [
            response,
        ],
        "iteration_count": (
            iteration_count + 1
        ),
        "run_status": RunStatus.RUNNING,
    }
#工具调用节点
async def supervisor_tool_node(
    state: SupervisorState,
    config: RunnableConfig,
) -> dict[str, Any]:
    """Execute supervisor control tool calls."""

    settings = (
        ResearchConfig.from_runnable_config(
            config
        )
    )

    messages = state.get(
        "messages",
        [],
    )

    if not messages:
        return {
            "run_status": RunStatus.FAILED,
            "errors": [
                AgentError(
                    kind=ErrorKind.INTERNAL,
                    message=(
                        "Supervisor has no messages."
                    ),
                    stage="supervisor_tools",
                    retryable=False,
                )
            ],
        }

    latest_message = messages[-1]

    if not isinstance(
        latest_message,
        AIMessage,
    ):
        return {
            "run_status": RunStatus.FAILED,
            "errors": [
                AgentError(
                    kind=ErrorKind.INTERNAL,
                    message=(
                        "The latest supervisor "
                        "message is not an AIMessage."
                    ),
                    stage="supervisor_tools",
                    retryable=False,
                )
            ],
        }

    tool_messages = []
    research_results = []
    collected_sources = []
    collected_evidence = []
    collected_raw_notes = []
    supervisor_errors = []
    #model_node返回的是一组tool_call,而不是一个，
    #conduct_calls，从AImessage里面获取到
    #ConductResearch的，也就是多少个子的search
    conduct_calls = [
        tool_call
        for tool_call
        in latest_message.tool_calls
        if tool_call["name"]
        == ConductResearch.__name__
    ]

    run_started_at_epoch = state.get(
        "run_started_at_epoch",
    )
    existing_research_results = state.get(
        "research_results",
        [],
    )
    remaining_seconds = None

    if run_started_at_epoch is not None:
        remaining_seconds = max(
            0.0,
            (
                settings.total_run_time_budget_seconds
                - max(
                    0.0,
                    time() - run_started_at_epoch,
                )
            ),
        )

    budget_blocked_conduct_calls = []

    if (
        conduct_calls
        and existing_research_results
        and remaining_seconds is not None
        and remaining_seconds
        < settings.minimum_remaining_seconds_for_researcher
    ):
        budget_blocked_conduct_calls = conduct_calls
        allowed_conduct_calls = []
        rejected_conduct_calls = []
    else:
        # Limit parallel delegation only after the budget check.
        allowed_conduct_calls = conduct_calls[
            :MAX_CONCURRENT_RESEARCHERS
        ]
        rejected_conduct_calls = conduct_calls[
            MAX_CONCURRENT_RESEARCHERS:
        ]

    researcher_tasks = [
        researcher_subgraph.ainvoke(
            {
                "research_task": (
                    tool_call["args"][
                        "research_task"
                    ]
                )
            },
            config=config,
        )
        for tool_call
        in allowed_conduct_calls
    ]

    researcher_outputs = (
        await asyncio.gather(
            *researcher_tasks,
            return_exceptions=True,
        )
    )

    existing_sources = state.get(
        "sources",
        [],
    )

    seen_urls = {
        str(source.url)
        for source in existing_sources
    }

    for tool_call, output in zip(
        allowed_conduct_calls,
        researcher_outputs,
    ):
        tool_call_id = tool_call["id"]

        research_task = tool_call[
            "args"
        ]["research_task"]

        if isinstance(output, Exception):
            researcher_error = classify_exception(
                exception=output,
                stage="supervisor_tools",
                tool_name=ConductResearch.__name__,
            )

            tool_messages.append(
                ToolMessage(
                    content=(
                        "Researcher execution "
                        "failed: "
                        f"{researcher_error.message}"
                    ),
                    name=(
                        ConductResearch.__name__
                    ),
                    tool_call_id=tool_call_id,
                )
            )

            supervisor_errors.append(
                researcher_error
            )

            continue

        compressed_research = output.get(
            "compressed_research",
            "",
        )

        researcher_status = output.get(
            "run_status",
            RunStatus.FAILED,
        )

        if compressed_research:
            research_results.append(
                compressed_research
            )

        for source in output.get(
            "sources",
            [],
        ):
            normalized_url = str(
                source.url
            )

            if normalized_url in seen_urls:
                continue

            seen_urls.add(
                normalized_url
            )

            collected_sources.append(
                source
            )

        collected_raw_notes.extend(
            output.get(
                "raw_notes",
                [],
            )
        )

        collected_evidence.extend(
            output.get(
                "evidence",
                [],
            )
        )

        supervisor_errors.extend(
            output.get(
                "errors",
                [],
            )
        )

        tool_content = json.dumps(
            {
                "research_task": (
                    research_task
                ),
                "run_status": str(
                    researcher_status
                ),
                "research_result": (
                    compressed_research
                    or (
                        "No compressed research "
                        "was produced."
                    )
                ),
            },
            ensure_ascii=False,
        )

        tool_messages.append(
            ToolMessage(
                content=tool_content,
                name=(
                    ConductResearch.__name__
                ),
                tool_call_id=tool_call_id,
            )
        )

    for tool_call in rejected_conduct_calls:
        error_message = (
            "Research task was not executed "
            "because the per-round researcher "
            "limit was exceeded."
        )

        tool_messages.append(
            ToolMessage(
                content=error_message,
                name=(
                    ConductResearch.__name__
                ),
                tool_call_id=tool_call["id"],
            )
        )

        supervisor_errors.append(
            AgentError(
                kind=ErrorKind.INVALID_INPUT,
                message=error_message,
                stage="supervisor_tools",
                retryable=True,
                tool_name=(
                    ConductResearch.__name__
                ),
            )
        )

    for tool_call in budget_blocked_conduct_calls:
        tool_messages.append(
            ToolMessage(
                content=(
                    "Research task was not started because "
                    "the remaining run budget is reserved "
                    "for final report generation."
                ),
                name=ConductResearch.__name__,
                tool_call_id=tool_call["id"],
            )
        )

    non_research_calls = [
        tool_call
        for tool_call
        in latest_message.tool_calls
        if tool_call["name"]
        != ConductResearch.__name__
    ]

    for tool_call in non_research_calls:
        tool_name = tool_call["name"]
        tool_call_id = tool_call["id"]
        tool_args = tool_call["args"]

        if tool_name == think_tool.name:
            execution = await execute_tool_call(
                operation=lambda tool_args=tool_args: (
                    think_tool.ainvoke(
                        tool_args,
                        config=config,
                    )
                ),
                config=config,
                stage="supervisor_tools",
                tool_name=tool_name,
            )

            if execution.succeeded:
                result = execution.value

                tool_messages.append(
                    ToolMessage(
                        content=str(result),
                        name=tool_name,
                        tool_call_id=tool_call_id,
                    )
                )

            else:
                final_error = execution.errors[-1]

                tool_messages.append(
                    ToolMessage(
                        content=(
                            "Think tool failed: "
                            f"{final_error.message}"
                        ),
                        name=tool_name,
                        tool_call_id=tool_call_id,
                    )
                )

                supervisor_errors.extend(
                    execution.errors
                )

        elif (
            tool_name
            == SupervisorComplete.__name__
        ):
            reason = tool_args.get(
                "reason",
                "",
            )

            tool_messages.append(
                ToolMessage(
                    content=(
                        "Supervisor marked research "
                        f"complete: {reason}"
                    ),
                    name=tool_name,
                    tool_call_id=tool_call_id,
                )
            )

        else:
            error_message = (
                f"Unknown supervisor tool: "
                f"{tool_name}"
            )

            tool_messages.append(
                ToolMessage(
                    content=error_message,
                    name=tool_name,
                    tool_call_id=tool_call_id,
                )
            )

            supervisor_errors.append(
                AgentError(
                    kind=ErrorKind.UNKNOWN_TOOL,
                    message=error_message,
                    stage="supervisor_tools",
                    retryable=False,
                    tool_name=tool_name,
                )
            )

    update: dict[str, Any] = {
        "messages": tool_messages,
        "run_status": RunStatus.RUNNING,
    }

    if budget_blocked_conduct_calls:
        update["budget_exhausted"] = True

    all_research_results = [
        *state.get("research_results", []),
        *research_results,
    ]
    if (
        all_research_results
        and run_started_at_epoch is not None
    ):
        elapsed_seconds = max(
            0.0,
            time() - run_started_at_epoch,
        )
        remaining_seconds = max(
            0.0,
            (
                settings.total_run_time_budget_seconds
                - elapsed_seconds
            ),
        )
        update["budget_exhausted"] = (
            remaining_seconds
            < settings.minimum_remaining_seconds_for_researcher
        )

    if research_results:
        update["research_results"] = (
            research_results
        )

    if collected_sources:
        update["sources"] = (
            collected_sources
        )

    if collected_evidence:
        update["evidence"] = (
            collected_evidence
        )

    if collected_raw_notes:
        update["raw_notes"] = (
            collected_raw_notes
        )

    if supervisor_errors:
        update["errors"] = (
            supervisor_errors
        )

    return update

# 下一步：Supervisor 路由与 Graph

# 1. 初始化后的路由
def route_after_supervisor_initialization(
    state: SupervisorState,
) -> Literal["supervisor_model", "end"]:
    """Route after supervisor initialization."""

    if state.get("run_status") == (
        RunStatus.FAILED
    ):
        return "end"

    return "supervisor_model"

# 2. 模型决策后的路由
def route_after_supervisor_model(
    state: SupervisorState,
) -> Literal[
    "supervisor_tools",
    "finalize",
    "end",
]:
    """Route after the supervisor model responds."""

    if state.get("run_status") == (
        RunStatus.FAILED
    ):
        return "end"

    messages = state.get(
        "messages",
        [],
    )

    if not messages:
        return "finalize"

    latest_message = messages[-1]

    if not isinstance(
        latest_message,
        AIMessage,
    ):
        return "finalize"

    if not latest_message.tool_calls:
        return "finalize"

    return "supervisor_tools"
# 3. 查找最近的 Supervisor AIMessage
def find_latest_supervisor_ai_message(
    state: SupervisorState,
) -> AIMessage | None:
    """Return the latest supervisor AI message."""

    messages = state.get(
        "messages",
        [],
    )

    return next(
        (
            message
            for message in reversed(messages)
            if isinstance(message, AIMessage)
        ),
        None,
    )

# 4. Tool 执行后的路由
def route_after_supervisor_tools(
    state: SupervisorState,
) -> Literal[
    "supervisor_model",
    "finalize",
    "end",
]:
    """Route after supervisor tools execute."""

    if state.get("run_status") == (
        RunStatus.FAILED
    ):
        return "end"

    if (
        state.get("budget_exhausted", False)
        and state.get("research_results", [])
    ):
        return "finalize"

    latest_ai_message = (
        find_latest_supervisor_ai_message(
            state
        )
    )

    if latest_ai_message is None:
        return "finalize"

    called_tool_names = {
        tool_call["name"]
        for tool_call
        in latest_ai_message.tool_calls
    }

    research_results = state.get(
        "research_results",
        [],
    )

    supervisor_completed = (
        SupervisorComplete.__name__
        in called_tool_names
    )

    if (
        supervisor_completed
        and research_results
    ):
        return "finalize"

    iteration_count = state.get(
        "iteration_count",
        0,
    )

    if iteration_count >= (
        MAX_SUPERVISOR_ITERATIONS
    ):
        return "finalize"

    return "supervisor_model"

# 5. Finalize Node
def finalize_supervisor(
    state: SupervisorState,
) -> dict[str, Any]:
    """Finalize the supervisor result."""

    research_results = state.get(
        "research_results",
        [],
    )

    errors = state.get(
        "errors",
        [],
    )

    if research_results and errors:
        final_status = RunStatus.PARTIAL

    elif research_results:
        final_status = RunStatus.SUCCESS

    else:
        final_status = RunStatus.PARTIAL

    return {
        "run_status": final_status,
    }
"""
为什么单独增加这个 Node？
因为如果 SupervisorComplete 后直接进入 END，State 可能还保持：
RunStatus.RUNNING
finalize_supervisor 负责把 Supervisor 的最终运行状态明确设置为：
SUCCESS
PARTIAL
"""
# 6. 构建 Supervisor Graph
supervisor_builder = StateGraph(
    SupervisorState,
    input_schema=SupervisorInputState,
    output_schema=SupervisorOutputState,
)
supervisor_builder.add_node(
    "initialize_supervisor",
    initialize_supervisor,
)

supervisor_builder.add_node(
    "supervisor_model",
    supervisor_model_node,
)

supervisor_builder.add_node(
    "supervisor_tools",
    supervisor_tool_node,
)

supervisor_builder.add_node(
    "finalize_supervisor",
    finalize_supervisor,
)

supervisor_builder.add_edge(
    START,
    "initialize_supervisor",
)
# 初始化路由：
supervisor_builder.add_conditional_edges(
    "initialize_supervisor",
    route_after_supervisor_initialization,
    {
        "supervisor_model": (
            "supervisor_model"
        ),
        "end": END,
    },
)
# 模型路由：
supervisor_builder.add_conditional_edges(
    "supervisor_model",
    route_after_supervisor_model,
    {
        "supervisor_tools": (
            "supervisor_tools"
        ),
        "finalize": (
            "finalize_supervisor"
        ),
        "end": END,
    },
)
# Tool 路由：
supervisor_builder.add_conditional_edges(
    "supervisor_tools",
    route_after_supervisor_tools,
    {
        "supervisor_model": (
            "supervisor_model"
        ),
        "finalize": (
            "finalize_supervisor"
        ),
        "end": END,
    },
)

# 结束：
supervisor_builder.add_edge(
    "finalize_supervisor",
    END,
)

# 编译：
supervisor_subgraph = (
    supervisor_builder.compile()
)
