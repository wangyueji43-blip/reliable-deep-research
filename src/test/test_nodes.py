from langchain_core.messages import (
    AIMessage,
    HumanMessage,
)

from reliable_research.nodes import (
    create_brief_node,
)

from reliable_research.state import (
    ErrorKind,
    RunStatus,
)

import pytest
import  reliable_research.nodes as nodes
from reliable_research.tools import fake_search
"""brief测试"""
# def test_create_brief_from_latest_user_message():
#     state = {
#         "messages": [
#             HumanMessage(
#                 content="最初的问题"
#             ),
#             AIMessage(
#                 content="请补充要求"
#             ),
#             HumanMessage(
#                 content=(
#                     "  研究 LangGraph State  "
#                 )
#             ),
#         ]
#     }

#     update = create_brief_node(
#         state
#     )

#     assert update["research_brief"] == (
#         "研究 LangGraph State"
#     )

#     assert update["run_status"] == (
#         RunStatus.RUNNING
#     )

#     assert "errors" not in update

# def test_create_brief_fails_without_user_message():
#     state = {
#         "messages": [
#             AIMessage(
#                 content="没有用户消息"
#             )
#         ]
#     }

#     update = create_brief_node(
#         state
#     )

#     assert update["run_status"] == (
#         RunStatus.FAILED
#     )

#     assert len(update["errors"]) == 1

#     error = update["errors"][0]

#     assert error.kind == (
#         ErrorKind.INVALID_INPUT
#     )

#     assert error.stage == (
#         "create_brief"
#     )

#     assert error.retryable is False

# def test_create_brief_rejects_empty_text():
#     state = {
#         "messages": [
#             HumanMessage(
#                 content="   "
#             )
#         ]
#     }

#     update = create_brief_node(
#         state
#     )

#     assert update["run_status"] == (
#         RunStatus.FAILED
#     )

#     assert update["errors"][0].kind == (
#         ErrorKind.INVALID_INPUT
#     )
# """search test"""
# @pytest.mark.anyio
# async def test_search_node_returns_sources():
#     state = {
#         "research_brief": (
#             "研究 LangGraph 的状态管理"
#         )
#     }

#     update = await nodes.search_node(state)

#     assert update["run_status"] == (
#         RunStatus.RUNNING
#     )

#     assert len(update["sources"]) == 1

#     source = update["sources"][0]

#     assert source.provider == "fake_search"
#     assert source.title == "LangGraph Overview"
#     assert "errors" not in update

# @pytest.mark.anyio
# async def test_search_node_rejects_empty_brief():
#     state = {
#         "research_brief": "   ",
#     }

#     update = await nodes.search_node(state)

#     assert update["run_status"] == (
#         RunStatus.FAILED
#     )

#     assert len(update["errors"]) == 1

#     error = update["errors"][0]

#     assert error.kind == (
#         ErrorKind.INVALID_INPUT
#     )

#     assert error.stage == "search"
#     assert error.retryable is False

# class FailingSearch:
#     async def ainvoke(self, args):
#         raise RuntimeError(
#             "Search service unavailable."
#         )
# #这里是把之前的fake_search替换为一个错误的FailingSearch了
# @pytest.mark.anyio
# async def test_search_node_handles_tool_error(
#     monkeypatch,
# ):
#     monkeypatch.setattr(
#         nodes,
#         "fake_search",
#         FailingSearch(),
#     )

#     state = {
#         "research_brief": (
#             "研究 LangGraph"
#         )
#     }

#     update = await nodes.search_node(state)

#     assert update["run_status"] == (
#         RunStatus.FAILED
#     )

#     assert len(update["errors"]) == 1

#     error = update["errors"][0]

#     assert error.kind == ErrorKind.INTERNAL
#     assert error.stage == "search"
#     assert error.tool_name == "fake_search"
#     assert error.retryable is False

#     assert (
#         "Search service unavailable"
#         in error.message
#     )

# """write_report_node test"""

# from langchain_core.messages import AIMessage

# from reliable_research.state import Source
# # 1. 创建测试用 Source
# def make_test_source() -> Source:
#     return Source(
#         source_id="source-1",
#         title="LangGraph Overview",
#         url="https://example.com/langgraph",
#         snippet=(
#             "LangGraph supports stateful "
#             "agent workflows."
#         ),
#         provider="fake_search",
#     )
# # 2. 创建成功模型
# class SuccessfulReportModel:
#     async def ainvoke(self, messages):
#         return AIMessage(
#             content=(
#                 "LangGraph supports stateful "
#                 "workflows [1]."
#             )
#         )
# # 3. 正常生成报告的测试    
# @pytest.mark.anyio
# async def test_write_report_node_returns_report(
#     monkeypatch,
# ):
#     monkeypatch.setattr(
#         nodes,
#         "get_report_model",
#         lambda: SuccessfulReportModel(),
#     )

#     state = {
#         "research_brief": (
#             "研究 LangGraph 的状态管理"
#         ),
#         "sources": [
#             make_test_source(),
#         ],
#     }

#     update = await nodes.write_report_node(
#         state
#     )

#     assert update["run_status"] == (
#         RunStatus.SUCCESS
#     )

#     assert update["final_report"] == (
#         "LangGraph supports stateful "
#         "workflows [1]."
#     )

#     assert len(update["messages"]) == 1
#     assert isinstance(
#         update["messages"][0],
#         AIMessage,
#     )

#     assert "errors" not in update
# # 4. 没有 Source 的测试
# @pytest.mark.anyio
# async def test_write_report_requires_sources():
#     state = {
#         "research_brief": (
#             "研究 LangGraph"
#         ),
#         "sources": [],
#     }

#     update = await nodes.write_report_node(
#         state
#     )

#     assert update["run_status"] == (
#         RunStatus.FAILED
#     )

#     assert len(update["errors"]) == 1

#     error = update["errors"][0]

#     assert error.kind == (
#         ErrorKind.INVALID_INPUT
#     )
#     assert error.stage == "write_report"
#     assert error.retryable is False

# #5. 模型异常测试
# class FailingReportModel:
#     async def ainvoke(self, messages):
#         raise RuntimeError(
#             "Model service unavailable."
#         )
# @pytest.mark.anyio
# async def test_write_report_handles_model_error(
#     monkeypatch,
# ):
#     monkeypatch.setattr(
#         nodes,
#         "get_report_model",
#         lambda: FailingReportModel(),
#     )

#     state = {
#         "research_brief": (
#             "研究 LangGraph"
#         ),
#         "sources": [
#             make_test_source(),
#         ],
#     }

#     update = await nodes.write_report_node(
#         state
#     )

#     assert update["run_status"] == (
#         RunStatus.FAILED
#     )

#     error = update["errors"][0]

#     assert error.kind == ErrorKind.INTERNAL
#     assert error.stage == "write_report"
#     assert error.retryable is True

#     assert (
#         "Model service unavailable"
#         in error.message
#     )