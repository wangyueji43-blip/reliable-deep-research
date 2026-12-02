"""Graph nodes for the research workflow."""

from typing import Any

import asyncio

from time import time

from langchain_core.runnables import (
    RunnableConfig,
)

from reliable_research.error_handling import (
    execute_model_call,
)

from reliable_research.context_management import (
    build_balanced_text_context,
    format_evidence_context,
    source_to_evidence,
)
from reliable_research.config import (
    ResearchConfig,
)

from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
)

from reliable_research.tools import get_search_tool
from reliable_research.model import (
    get_planner_model,
    get_report_model,
)
from reliable_research.state import (
    AgentError,
    ErrorKind,
    ResearchState,
    RunStatus,
    ResearchPlan,
)


"""
HumanMessage 是怎么回事？
这里并不是我们的代码“继承了 HumanMessage”，而是在判断：
isinstance(message, HumanMessage)
意思是：
判断当前的 message 对象，是不是 HumanMessage 类型的实例。
LangChain 用不同的 Message 类表示不同角色：
HumanMessage(content="用户的问题")
AIMessage(content="模型的回答")
SystemMessage(content="系统指令")
ToolMessage(content="工具结果", tool_call_id="...")
它们都继承自更基础的 BaseMessage，通常都有这些信息：
message.content       # 消息正文
message.id            # 消息 ID，可能为空
message.name          # 可选名称
message.additional_kwargs
message.response_metadata
"""

async def create_brief_node(
    state: ResearchState,
    config: RunnableConfig,
) -> dict[str, Any]:
    """Create a research brief and search plan."""

    run_started_at_epoch = state.get(
        "run_started_at_epoch",
        time(),
    )

    messages = state.get(
        "messages",
        [],
    )

    latest_user_message = next(
        (
            message
            for message in reversed(messages)
            if isinstance(message, HumanMessage)
        ),
        None,
    )

    if latest_user_message is None:
        return {
            "run_status": RunStatus.FAILED,
            "errors": [
                AgentError(
                    kind=ErrorKind.INVALID_INPUT,
                    message=(
                        "No user message was provided."
                    ),
                    stage="create_brief",
                    retryable=False,
                )
            ],
        }

    content = latest_user_message.content

    if (
        not isinstance(content, str)
        or not content.strip()
    ):
        return {
            "run_status": RunStatus.FAILED,
            "errors": [
                AgentError(
                    kind=ErrorKind.INVALID_INPUT,
                    message=(
                        "The latest user message must "
                        "contain non-empty text."
                    ),
                    stage="create_brief",
                    retryable=False,
                )
            ],
        }

    system_prompt = (
         "You are a concise research planner. "
    "Transform the user's request into a short, "
    "self-contained research brief. Generate exactly "
    "2 complementary web search queries. Keep each "
    "query focused and avoid overlap. Keep each "
    "rationale to one short sentence."
    )

    execution = await execute_model_call(
        operation=lambda: (
            get_planner_model()
            .with_structured_output(
                ResearchPlan
            )
            .ainvoke(
                [
                    SystemMessage(
                        content=system_prompt,
                    ),
                    HumanMessage(
                        content=content.strip(),
                    ),
                ],
                config=config,
            )
        ),
        config=config,
        stage="create_brief",
    )

    if (
        not execution.succeeded
        or execution.value is None
    ):
        return {
            "run_status": RunStatus.FAILED,
            "errors": execution.errors,
        }

    plan = execution.value

    if (
        not plan.research_brief.strip()
        or not plan.search_queries
    ):
        return {
            "run_status": RunStatus.FAILED,
            "errors": [
                AgentError(
                    kind=ErrorKind.INTERNAL,
                    message=(
                        "Planner returned an incomplete "
                        "research plan."
                    ),
                    stage="create_brief",
                    retryable=True,
                )
            ],
        }

    return {
        "run_started_at_epoch": (
            run_started_at_epoch
        ),
        "research_brief": (
            plan.research_brief.strip()
        ),
        "search_queries": (
            plan.search_queries
        ),
        "run_status": RunStatus.RUNNING,
    }

async def search_node(
    state: ResearchState,
    config: RunnableConfig,
) -> dict[str, Any]:
    """Execute planned search queries in parallel."""

    search_queries = state.get(
        "search_queries",
        [],
    )

    if not search_queries:
        return {
            "run_status": RunStatus.FAILED,
            "errors": [
                AgentError(
                    kind=ErrorKind.INVALID_INPUT,
                    message=(
                        "At least one search query "
                        "is required."
                    ),
                    stage="search",
                    retryable=False,
                )
            ],
        }

    try:
        search_tool = get_search_tool()
        tool_name = search_tool.name
    except Exception as exc:
        return {
            "run_status": RunStatus.FAILED,
            "errors": [
                AgentError(
                    kind=ErrorKind.UNKNOWN_TOOL,
                    message=str(exc),
                    stage="search",
                    retryable=False,
                    tool_name=(
                        "unknown_search_tool"
                    ),
                )
            ],
        }

    search_tasks = [
        search_tool.ainvoke(
            {
                "query": search_query.query,
            },
            config=config,
        )
        for search_query in search_queries
    ]

    search_results = await asyncio.gather(
        *search_tasks,
        return_exceptions=True,
    )

    collected_sources = []
    source_queries: dict[str, Any] = {}
    search_errors = []

    for search_query, result in zip(
        search_queries,
        search_results,
    ):
        if isinstance(result, Exception):
            search_errors.append(
                AgentError(
                    kind=ErrorKind.INTERNAL,
                    message=(
                        f"Search query "
                        f"{search_query.query!r} "
                        f"failed: {result}"
                    ),
                    stage="search",
                    retryable=True,
                    tool_name=tool_name,
                )
            )
            continue

        for source in result:
            collected_sources.append(source)
            source_queries.setdefault(
                str(source.url),
                search_query,
            )

    unique_sources = []
    seen_urls = set()

    for source in collected_sources:
        normalized_url = str(source.url)

        if normalized_url in seen_urls:
            continue

        seen_urls.add(normalized_url)
        unique_sources.append(source)

    collected_evidence = [
        source_to_evidence(
            source=source,
            research_task=(
                source_queries[str(source.url)].rationale
                or state.get("research_brief", "")
            ),
            query=(
                source_queries[str(source.url)].query
            ),
        )
        for source in unique_sources
    ]

    if not unique_sources:
        return {
            "run_status": RunStatus.FAILED,
            "errors": (
                search_errors
                or [
                    AgentError(
                        kind=ErrorKind.INTERNAL,
                        message=(
                            "Search completed without "
                            "returning any sources."
                        ),
                        stage="search",
                        retryable=True,
                        tool_name=tool_name,
                    )
                ]
            ),
        }

    if search_errors:
        return {
            "sources": unique_sources,
            "evidence": collected_evidence,
            "research_results": [
                "\n\n".join(
                    (
                        f"Title: {source.title}\n"
                        f"URL: {source.url}\n"
                        f"Evidence: {source.snippet}"
                    )
                    for source in unique_sources
                )
            ],
            "errors": search_errors,
            "run_status": RunStatus.PARTIAL,
        }

    return {
        "sources": unique_sources,
        "evidence": collected_evidence,
        "research_results": [
            "\n\n".join(
                (
                    f"Title: {source.title}\n"
                    f"URL: {source.url}\n"
                    f"Evidence: {source.snippet}"
                )
                for source in unique_sources
            )
        ],
        "run_status": RunStatus.RUNNING,
    }

# async def search_node(
#     state: ResearchState,
# ) -> dict[str, Any]:
#     """Search for sources using the research brief."""

#     research_brief = state.get(
#         "research_brief",
#         "",
#     )

#     if not research_brief.strip():
#         return {
#             "run_status": RunStatus.FAILED,
#             "errors": [
#                 AgentError(
#                     kind=ErrorKind.INVALID_INPUT,
#                     message=(
#                         "Research brief must not be empty."
#                     ),
#                     stage="search",
#                     retryable=False,
#                 )
#             ],
#         }
#     tool_name = "unknown_search_tool"
#     try:
#         search_tool = get_search_tool()
#         tool_name = search_tool.name
#         sources = await search_tool.ainvoke(
#             {
#                 "query": research_brief,
#             }
#         )
#     except Exception as exc:
#         return {
#             "run_status": RunStatus.FAILED,
#             "errors": [
#                 AgentError(
#                     kind=ErrorKind.INTERNAL,
#                     message=str(exc),
#                     stage="search",
#                     retryable=False,
#                     tool_name=tool_name,
#                 )
#             ],
#         }

#     return {
#         "sources": sources,
#         "run_status": RunStatus.RUNNING,
#     }


async def write_report_node(
    state: ResearchState,
    config: RunnableConfig,
) -> dict[str, Any]:
    """Generate the final report from research results."""

    research_brief = state.get(
        "research_brief",
        "",
    )

    research_results = state.get(
        "research_results",
        [],
    )

    sources = state.get(
        "sources",
        [],
    )
    evidence = state.get(
        "evidence",
        [],
    )
    existing_errors = state.get(
        "errors",
        [],
    )

    previous_status = state.get(
        "run_status",
        RunStatus.RUNNING,
    )

    settings = (
        ResearchConfig.from_runnable_config(
            config
        )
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
                    stage="write_report",
                    retryable=False,
                )
            ],
        }

    if not research_results and not sources:
        return {
            "run_status": RunStatus.FAILED,
            "errors": [
                AgentError(
                    kind=ErrorKind.INVALID_INPUT,
                    message=(
                        "No research evidence is "
                        "available for the report."
                    ),
                    stage="write_report",
                    retryable=False,
                )
            ],
        }

    formatted_research_results = [
        (
            f"Research result {index}:\n"
            f"{result}"
        )
        for index, result in enumerate(
            research_results,
            start=1,
        )
    ]

    evidence_context, _ = (
        format_evidence_context(
            evidence=evidence,
            sources=sources,
            max_chars=(
                settings.max_final_report_context_chars
            ),
            max_sources=settings.max_final_sources,
        )
    )

    if evidence_context:
        research_context = evidence_context
    else:
        research_context = (
            build_balanced_text_context(
                items=formatted_research_results,
                max_chars=(
                    settings.max_final_report_context_chars
                ),
            )
        )

    source_context = "\n".join(
        (
            f"[{index}] {source.title}\n"
            f"URL: {source.url}"
        )
        for index, source in enumerate(
            sources[:settings.max_final_sources],
            start=1,
        )
    )

    system_prompt = (
        "You are a concise research report writer. "
        "Answer in the same language as the research "
        "task. Synthesize the researcher findings "
        "into one coherent report. Use only supplied "
        "evidence excerpts. Cite claims using the "
        "source number attached to each Evidence block, "
        "such as [1] and [2]. Do not invent facts or "
        "sources. Clearly state important evidence "
        "limitations. When answering in Chinese, "
        "keep the report under about 1000 Chinese "
        "characters."
    )

    user_prompt = (
        f"Research task:\n"
        f"{research_brief}\n\n"
        f"Researcher findings:\n"
        f"{research_context}\n\n"
        f"Available sources:\n"
        f"{source_context}\n\n"
        "Write the final research report."
    )

    fallback_report = (
        "# Research report (degraded mode)\n\n"
        "The report model did not return a usable "
        "answer within the execution budget. The "
        "bounded research evidence collected before "
        "that failure is preserved below.\n\n"
        f"{research_context}\n\n"
        "## Sources\n"
        f"{source_context}"
    )

    execution = await execute_model_call(
        operation=lambda: (
            get_report_model()
            .bind(
                max_tokens=(
                    settings.max_report_output_tokens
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
        stage="write_report",
        timeout_seconds=(
            settings.report_timeout_seconds
        ),
        max_retries=(
            settings.max_report_retries
        ),
    )

    if (
        not execution.succeeded
        or execution.value is None
    ):
        return {
            "final_report": fallback_report,
            "run_status": RunStatus.PARTIAL,
            "errors": execution.errors,
        }

    response = execution.value
    response_content = getattr(
        response,
        "content",
        response,
    )

    if (
        not isinstance(response_content, str)
        or not response_content.strip()
    ):
        return {
            "final_report": fallback_report,
            "run_status": RunStatus.PARTIAL,
            "errors": [
                AgentError(
                    kind=ErrorKind.INTERNAL,
                    message=(
                        "The report model returned "
                        "empty or unsupported content."
                    ),
                    stage="write_report",
                    retryable=True,
                )
            ],
        }

    if (
        previous_status == RunStatus.PARTIAL
        or existing_errors
    ):
        final_status = RunStatus.PARTIAL
    else:
        final_status = RunStatus.SUCCESS

    return {
        "final_report": (
            response_content.strip()
        ),
        "messages": [
            response,
        ],
        "run_status": final_status,
    }
