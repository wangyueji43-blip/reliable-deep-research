"""Researcher agent nodes and subgraph."""
#定义最大研究轮数
# MAX_RESEARCHER_ITERATIONS = 4
MAX_RESEARCHER_ITERATIONS = 3
MAX_RESEARCHER_SOURCES = 8
MAX_SOURCE_SNIPPET_LENGTH = 600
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
    format_evidence_context,
    select_task_and_latest_exchange,
    source_to_evidence,
)
from reliable_research.config import (
    ResearchConfig,
)

from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    AIMessage,
    ToolMessage,
)

import json

from reliable_research.model import (
    get_researcher_model,
    get_compression_model,
)
from reliable_research.state import (
    AgentError,
    ErrorKind,
    ResearcherState,
    RunStatus,
    Source,
)

from reliable_research.mcp_tools import (
    get_researcher_tools,
)
from reliable_research.tools import (
    research_complete,
)

from langgraph.graph import (
    END,
    START,
    StateGraph,
)
from reliable_research.state import (
    AgentError,
    ErrorKind,
    ResearcherInputState,
    ResearcherOutputState,
    ResearcherState,
    RunStatus,
    Source,
)

SOURCE_TOOL_NAMES = {
    "fake_search",
    "tavily_search",
    "search_internal_sources",
    "get_internal_source",
}

#子图边界隔离
def initialize_researcher(
    state: ResearcherState,
) -> dict[str, Any]:
    """Initialize one researcher task."""

    research_task = state.get(
        "research_task",
        "",
    )

    if not research_task.strip():
        return {
            "run_status": RunStatus.FAILED,
            "errors": [
                AgentError(
                    kind=ErrorKind.INVALID_INPUT,
                    message=(
                        "Research task must not "
                        "be empty."
                    ),
                    stage=(
                        "initialize_researcher"
                    ),
                    retryable=False,
                )
            ],
        }

    return {
        "messages": [
            HumanMessage(
                content=research_task.strip(),
            )
        ],
        "iteration_count": 0,
        "run_status": RunStatus.RUNNING,
    }

# 增加 Source 格式化函数
def format_sources_for_tool_message(
    sources: list[Source],
) -> str:
    """Serialize compact sources for the LLM."""

    serialized_sources = []

    for source in sources:
        serialized_source = (
            source.model_dump(
                mode="json",
            )
        )

        serialized_source["snippet"] = (
            source.snippet[
                :MAX_SOURCE_SNIPPET_LENGTH
            ]
        )

        serialized_sources.append(
            serialized_source
        )

    return json.dumps(
        serialized_sources,
        ensure_ascii=False,
    )
# def format_sources_for_tool_message(
#     sources: list[Source],
# ) -> str:
#     """Serialize sources for the LLM tool message."""

#     serialized_sources = [
#         source.model_dump(
#             mode="json",
#         )
#         for source in sources
#     ]

#     return json.dumps(
#         serialized_sources,
#         ensure_ascii=False,
#     )
#researcher节点

#添加MCP结果标准化函数
def extract_sources_from_value(
    value: Any,
) -> list[Source]:
    """Extract Source objects from tool output."""

    if value is None:
        return []

    # 第一种：
    # 工具已经返回项目内部的 Source。
    if isinstance(
        value,
        Source,
    ):
        return [
            value
        ]

    # 第二种：
    # 返回多个 Source、MCP content blocks，
    # 或者第三方搜索结果列表。
    if isinstance(
        value,
        list,
    ):
        sources: list[Source] = []

        for item in value:
            sources.extend(
                extract_sources_from_value(
                    item
                )
            )

        return sources

    if isinstance(
        value,
        dict,
    ):
        # 第三种：
        # 已经符合项目 Source 格式。
        internal_source_fields = {
            "source_id",
            "title",
            "url",
            "snippet",
            "provider",
        }

        if internal_source_fields.issubset(
            value.keys()
        ):
            return [
                Source.model_validate(
                    value
                )
            ]

        # 第四种：
        # Tavily MCP 的单条搜索结果。
        #
        # Tavily 使用：
        # id、title、url、content
        #
        # 项目使用：
        # source_id、title、url、
        # snippet、provider
        tavily_source_fields = {
            "title",
            "url",
            "content",
        }

        if tavily_source_fields.issubset(
            value.keys()
        ):
            source_id = (
                value.get("id")
                or value["url"]
            )

            return [
                Source(
                    source_id=str(
                        source_id
                    ),
                    title=str(
                        value["title"]
                    ),
                    url=value["url"],
                    snippet=str(
                        value.get(
                            "content",
                            "",
                        )
                    ),
                    provider="tavily_mcp",
                )
            ]

        # 第五种：
        # LangChain MCP Adapter 返回的
        # text content block。
        #
        # {
        #     "type": "text",
        #     "text": "{...JSON...}"
        # }
        if (
            value.get("type") == "text"
            and isinstance(
                value.get("text"),
                str,
            )
        ):
            try:
                decoded_value = (
                    json.loads(
                        value["text"]
                    )
                )
            except json.JSONDecodeError:
                return []

            return (
                extract_sources_from_value(
                    decoded_value
                )
            )

        # 第六种：
        # 不同 MCP Server 可能把来源放在
        # result、results 或 source 中。
        sources: list[Source] = []

        for nested_key in (
            "result",
            "results",
            "source",
        ):
            if nested_key in value:
                sources.extend(
                    extract_sources_from_value(
                        value[nested_key]
                    )
                )

        return sources

    # 第七种：
    # 工具直接返回 JSON 字符串。
    if isinstance(
        value,
        str,
    ):
        try:
            decoded_value = json.loads(
                value
            )
        except json.JSONDecodeError:
            return []

        return extract_sources_from_value(
            decoded_value
        )

    return []
#外层安全检查
def normalize_source_tool_result(
    result: Any,
) -> list[Source]:
    """Normalize local or MCP source results."""

    sources = extract_sources_from_value(
        result
    )

    if sources:
        return sources

    if result is None:
        return []

    if isinstance(
        result,
        (
            list,
            dict,
            str,
        ),
    ) and len(result) == 0:
        return []

    raise ValueError(
        "Source tool returned a non-empty "
        "result that could not be converted "
        "to Source objects."
    )

async def researcher_model_node(
    state: ResearcherState,
    config: RunnableConfig,
) -> dict[str, Any]:
    """Let the researcher decide its next action."""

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

    registry_execution = (
        await execute_tool_call(
            operation=lambda: (
                get_researcher_tools()
            ),
            config=config,
            stage="researcher_model",
            tool_name="tool_registry",
        )
    )

    if (
        not registry_execution.succeeded
        or registry_execution.value is None
    ):
        return {
            "run_status": RunStatus.FAILED,
            "errors": (
                registry_execution.errors
            ),
        }

    researcher_tools = (
        registry_execution.value
    )

    available_tool_names = ", ".join(
        tool.name
        for tool in researcher_tools
    )

    system_prompt = (
        "You are an autonomous researcher. "
        "Your task is to collect reliable "
        "evidence for the research assignment. "
        "Use available source-search tools to "
        "collect relevant evidence. "
        "The web search tool searches public "
        "internet sources. The internal source "
        "tool searches approved internal "
        "knowledge when it is available. "
        "Use think_tool to reflect on evidence "
        "gaps and decide what to search next. "
        "When sufficient evidence has been "
        "collected, call research_complete. "
        "Prefer authoritative and primary "
        "sources. Do not claim completion before "
        "gathering useful evidence. "
        f"Available tool names: "
        f"{available_tool_names}."
    )

    model_messages = (
        select_task_and_latest_exchange(
            messages
        )
    )

    evidence_context, _ = format_evidence_context(
        evidence=state.get("evidence", []),
        sources=state.get("sources", []),
        max_chars=(
            settings.max_researcher_decision_chars
        ),
    )

    if not evidence_context:
        evidence_context = (
            build_balanced_text_context(
                items=state.get(
                    "raw_notes",
                    [],
                ),
                max_chars=(
                    settings.max_researcher_decision_chars
                ),
            )
        )

    if evidence_context:
        model_messages.append(
            HumanMessage(
                content=(
                    "Accumulated evidence from all "
                    "completed searches follows. "
                    "Use it to identify evidence "
                    "gaps and decide the next action."
                    "\n\n"
                    f"{evidence_context}"
                )
            )
        )

    model_execution = (
        await execute_model_call(
            operation=lambda: (
                get_researcher_model()
                .bind_tools(
                    researcher_tools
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
            stage="researcher_model",
        )
    )

    if (
        not model_execution.succeeded
        or model_execution.value is None
    ):
        return {
            "run_status": RunStatus.FAILED,
            "errors": (
                model_execution.errors
            ),
        }

    response = model_execution.value
    return {
        "messages": [
            response,
        ],
        "iteration_count": (
            iteration_count + 1
        ),
        "run_status": RunStatus.RUNNING,
    }
#实现Tool Execution Node
async def researcher_tool_node(
    state: ResearcherState,
    config: RunnableConfig,
) -> dict[str, Any]:
    """Execute tool calls from the latest AI message."""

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
                        "Researcher has no messages."
                    ),
                    stage="researcher_tools",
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
                        "The latest researcher "
                        "message is not an "
                        "AIMessage."
                    ),
                    stage="researcher_tools",
                    retryable=False,
                )
            ],
        }

    registry_execution = (
        await execute_tool_call(
            operation=lambda: (
                get_researcher_tools()
            ),
            config=config,
            stage="researcher_tools",
            tool_name="tool_registry",
        )
    )

    if (
        not registry_execution.succeeded
        or registry_execution.value is None
    ):
        return {
            "run_status": RunStatus.FAILED,
            "errors": (
                registry_execution.errors
            ),
        }

    researcher_tools = (
        registry_execution.value
    )

    tools_by_name = {
        tool.name: tool
        for tool in researcher_tools
    }

    tool_messages: list[
        ToolMessage
    ] = []

    collected_sources: list[
        Source
    ] = []

    collected_evidence = []

    raw_notes: list[str] = []

    tool_errors: list[
        AgentError
    ] = []

    existing_sources = state.get(
        "sources",
        [],
    )

    seen_urls = {
        str(source.url)
        for source in existing_sources
    }

    limit = ResearchConfig.from_runnable_config(config).max_tool_calls_per_round
    for position, tool_call in enumerate(latest_message.tool_calls):
        if position >= limit:
            message = "Tool call skipped: per-round limit exceeded."
            tool_messages.append(ToolMessage(
                content=message, name=tool_call["name"],
                tool_call_id=tool_call["id"], status="error",
            ))
            tool_errors.append(AgentError(
                stage="researcher_tools", tool_name=tool_call["name"],
                kind=ErrorKind.INVALID_INPUT, message=message, retryable=False,
            ))
            continue
        tool_name = (
            tool_call["name"]
        )

        tool_call_id = (
            tool_call["id"]
        )

        tool_args = (
            tool_call["args"]
        )

        selected_tool = (
            tools_by_name.get(
                tool_name
            )
        )

        if selected_tool is None:
            error_message = (
                f"Unknown tool: {tool_name}"
            )

            tool_messages.append(
                ToolMessage(
                    content=error_message,
                    name=tool_name,
                    tool_call_id=(
                        tool_call_id
                    ),
                )
            )

            tool_errors.append(
                AgentError(
                    kind=(
                        ErrorKind.UNKNOWN_TOOL
                    ),
                    message=error_message,
                    stage="researcher_tools",
                    retryable=False,
                    tool_name=tool_name,
                )
            )

            continue

        tool_execution = await execute_tool_call(
            operation=lambda selected_tool=selected_tool,
            tool_args=tool_args: (
                selected_tool.ainvoke(
                    tool_args,
                    config=config,
                )
            ),
            config=config,
            stage="researcher_tools",
            tool_name=tool_name,
        )

        if not tool_execution.succeeded:
            final_error = tool_execution.errors[-1]

            tool_messages.append(
                ToolMessage(
                    content=(
                        "Tool execution failed: "
                        f"{final_error.message}"
                    ),
                    status="error",
                    name=tool_name,
                    tool_call_id=tool_call_id,
                )
            )

            tool_errors.extend(
                tool_execution.errors
            )
            continue

        result = tool_execution.value

        try:

            if (
                tool_name
                in SOURCE_TOOL_NAMES
            ):
                returned_sources = (
                    normalize_source_tool_result(
                        result
                    )
                )

                new_sources_for_call: list[
                    Source
                ] = []

                for source in returned_sources:
                    normalized_url = str(
                        source.url
                    )

                    if (
                        normalized_url
                        in seen_urls
                    ):
                        continue

                    current_source_count = (
                        len(existing_sources)
                        + len(
                            collected_sources
                        )
                    )

                    if (
                        current_source_count
                        >= MAX_RESEARCHER_SOURCES
                    ):
                        break

                    seen_urls.add(
                        normalized_url
                    )

                    collected_sources.append(
                        source
                    )

                    new_sources_for_call.append(
                        source
                    )

                    query_value = str(
                        tool_args.get(
                            "query",
                            tool_args.get(
                                "source_id",
                                state.get(
                                    "research_task",
                                    "research source",
                                ),
                            ),
                        )
                    ).strip()

                    collected_evidence.append(
                        source_to_evidence(
                            source=source,
                            research_task=state.get(
                                "research_task",
                                "research task",
                            ),
                            query=(
                                query_value
                                or "research source"
                            ),
                            max_excerpt_chars=(
                                MAX_SOURCE_SNIPPET_LENGTH
                            ),
                        )
                    )

                    raw_notes.append(
                        (
                            f"Title: "
                            f"{source.title}\n"
                            f"URL: "
                            f"{source.url}\n"
                            f"Content: "
                            f"{source.snippet[:MAX_SOURCE_SNIPPET_LENGTH]}"
                        )
                    )

                if new_sources_for_call:
                    tool_content = (
                        format_sources_for_tool_message(
                            new_sources_for_call
                        )
                    )
                else:
                    tool_content = (
                        "The source tool returned "
                        "no new unique sources "
                        "within the current limit."
                    )

            else:
                tool_content = str(
                    result
                )

            tool_messages.append(
                ToolMessage(
                    content=tool_content,
                    name=tool_name,
                    tool_call_id=(
                        tool_call_id
                    ),
                )
            )

        except Exception as exception:
            processing_error = classify_exception(
                exception=exception,
                stage="researcher_tools",
                tool_name=tool_name,
            )

            tool_messages.append(
                ToolMessage(
                    content=(
                        "Tool execution failed: "
                        f"{processing_error.message}"
                    ),
                    name=tool_name,
                    tool_call_id=(
                        tool_call_id
                    ),
                )
            )

            tool_errors.append(
                processing_error
            )

    update: dict[str, Any] = {
        "messages": tool_messages,
        "run_status": RunStatus.RUNNING,
    }

    if collected_sources:
        update["sources"] = (
            collected_sources
        )

    if collected_evidence:
        update["evidence"] = (
            collected_evidence
        )

    if raw_notes:
        update["raw_notes"] = (
            raw_notes
        )

    if tool_errors:
        update["errors"] = (
            tool_errors
        )

    return update

#路由
#初始化后的路由
def route_after_initialization(
    state: ResearcherState,
) -> Literal["researcher_model", "end"]:
    """Route after researcher initialization."""

    if state.get("run_status") == (
        RunStatus.FAILED
    ):
        return "end"

    return "researcher_model"
#模型决策后的路由
def route_after_researcher_model(
    state: ResearcherState,
) -> Literal[
    "researcher_tools",
    "compress",
    "end",
]:
    """Route after the researcher model responds."""

    if state.get("run_status") == (
        RunStatus.FAILED
    ):
        return "end"

    messages = state.get(
        "messages",
        [],
    )

    if not messages:
        return "compress"

    latest_message = messages[-1]

    if not isinstance(
        latest_message,
        AIMessage,
    ):
        return "compress"

    if not latest_message.tool_calls:
        return "compress"

    return "researcher_tools"

#找到最近的一次AImessage，也就是模型的决策结果
def find_latest_ai_message(
    state: ResearcherState,
) -> AIMessage | None:
    """Return the most recent AI message."""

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

def route_after_researcher_tools(
    state: ResearcherState,
) -> Literal["researcher_model", "compress", "end"]:
    """Route after researcher tools execute."""

    if state.get("run_status") == (
        RunStatus.FAILED
    ):
        return "end"

    latest_ai_message = (
        find_latest_ai_message(state)
    )

    if latest_ai_message is None:
        return "compress"

    completion_ids = {
        call["id"] for call in latest_ai_message.tool_calls
        if call["name"] == research_complete.name
    }
    if any(
        isinstance(message, ToolMessage)
        and message.status == "success"
        and message.name == research_complete.name
        and message.tool_call_id in completion_ids
        for message in state.get("messages", [])
    ):
        return "compress"

    iteration_count = state.get(
        "iteration_count",
        0,
    )

    if iteration_count >= (
        MAX_RESEARCHER_ITERATIONS
    ):
        return "compress"

    return "researcher_model"
#实现压缩节点
async def compress_research_node(
    state: ResearcherState,
    config: RunnableConfig,
) -> dict[str, Any]:
    """Compress raw research into a concise result."""

    research_task = state.get(
        "research_task",
        "",
    )

    raw_notes = state.get(
        "raw_notes",
        [],
    )

    sources = state.get(
        "sources",
        [],
    )

    settings = (
        ResearchConfig.from_runnable_config(
            config
        )
    )

    if not raw_notes:
        return {
            "compressed_research": (
                "No usable research evidence "
                "was collected."
            ),
            "run_status": RunStatus.PARTIAL,
        }

    notes_text, _ = format_evidence_context(
        evidence=state.get("evidence", []),
        sources=sources,
        max_chars=(
            settings.max_compression_input_chars
        ),
    )

    if not notes_text:
        notes_text = build_balanced_text_context(
            items=raw_notes,
            max_chars=(
                settings.max_compression_input_chars
            ),
        )

    system_prompt = (
        "You are a research compression assistant. "
        "Summarize the collected evidence for the "
        "assigned research task. Preserve important "
        "facts, disagreements, and source numbers. "
        "Do not introduce information that is "
        "not present in the notes. Keep the result "
        "concise and useful for a supervisor that "
        "will later write a final report."
    )

    user_prompt = (
        f"Research task:\n"
        f"{research_task}\n\n"
        f"Collected notes:\n"
        f"{notes_text}"
    )

    execution = await execute_model_call(
        operation=lambda: (
            get_compression_model()
            .bind(
                max_tokens=(
                    settings.max_compression_output_tokens
                ),
                extra_body={
                    "enable_thinking": False,
                },
            )
            .ainvoke(
                [
                    SystemMessage(
                        content=system_prompt,
                    ),
                    HumanMessage(
                        content=user_prompt,
                    ),
                ],
                config=config,
            )
        ),
        config=config,
        stage="compress_research",
        timeout_seconds=(
            settings.compression_timeout_seconds
        ),
        max_retries=(
            settings.max_compression_retries
        ),
    )

    if (
        not execution.succeeded
        or execution.value is None
    ):
        return {
            "compressed_research": notes_text,
            "run_status": RunStatus.PARTIAL,
            "errors": execution.errors,
        }

    response = execution.value
    compressed_content = response.content

    if (
        not isinstance(
            compressed_content,
            str,
        )
        or not compressed_content.strip()
    ):
        response_metadata = (
            response.response_metadata
            if isinstance(
                response.response_metadata,
                dict,
            )
            else {}
        )
        additional_kwargs = (
            response.additional_kwargs
            if isinstance(
                response.additional_kwargs,
                dict,
            )
            else {}
        )
        reasoning_content = (
            additional_kwargs.get(
                "reasoning_content"
            )
        )
        content_length = (
            len(compressed_content)
            if hasattr(
                compressed_content,
                "__len__",
            )
            else None
        )
        reasoning_length = (
            len(reasoning_content)
            if isinstance(
                reasoning_content,
                str,
            )
            else None
        )
        finish_reason = (
            response_metadata.get(
                "finish_reason"
            )
        )

        return {
            "compressed_research": notes_text,
            "run_status": RunStatus.PARTIAL,
            "errors": [
                AgentError(
                    kind=ErrorKind.INTERNAL,
                    message=(
                        "Compression model returned "
                        "empty or unsupported content. "
                        f"content_type="
                        f"{type(compressed_content).__name__}, "
                        f"content_length={content_length}, "
                        f"finish_reason={finish_reason!r}, "
                        f"reasoning_length={reasoning_length}, "
                        f"additional_keys="
                        f"{sorted(additional_kwargs)}."
                    ),
                    stage="compress_research",
                    retryable=True,
                )
            ],
        }

    final_status = (
        RunStatus.SUCCESS
        if sources
        else RunStatus.PARTIAL
    )

    return {
        "compressed_research": (
            compressed_content.strip()
        ),
        "run_status": final_status,
    }

# 构建 Researcher Graph
researcher_builder = StateGraph(
    ResearcherState,
    input_schema=ResearcherInputState,
    output_schema=ResearcherOutputState,
)

researcher_builder.add_node(
    "initialize_researcher",
    initialize_researcher,
)

researcher_builder.add_node(
    "researcher_model",
    researcher_model_node,
)

researcher_builder.add_node(
    "researcher_tools",
    researcher_tool_node,
)

researcher_builder.add_node(
    "compress_research",
    compress_research_node,
)

researcher_builder.add_edge(
    START,
    "initialize_researcher",
)

researcher_builder.add_conditional_edges(
    "initialize_researcher",
    route_after_initialization,
    {
        "researcher_model": (
            "researcher_model"
        ),
        "end": END,
    },
)

researcher_builder.add_conditional_edges(
    "researcher_model",
    route_after_researcher_model,
    {
        "researcher_tools": (
            "researcher_tools"
        ),
        "compress": (
            "compress_research"
        ),
        "end": END,
    },
)

researcher_builder.add_conditional_edges(
    "researcher_tools",
    route_after_researcher_tools,
    {
        "researcher_model": (
            "researcher_model"
        ),
        "compress": (
            "compress_research"
        ),
        "end": END,
    },
)

researcher_builder.add_edge(
    "compress_research",
    END,
)

researcher_subgraph = (
    researcher_builder.compile()
)
