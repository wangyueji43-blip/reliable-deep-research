"""Run the research graph with a real model."""

import asyncio

from langchain_core.messages import HumanMessage

from reliable_research.graph import research_graph
from reliable_research.state import RunStatus

# 测试1，问题固定，brief==问题，search结果固定，只调用LLM生成
async def main() -> None:
    result = await research_graph.ainvoke(
        {
            "messages": [
                HumanMessage(
                    content=(
                        "请解释 LangGraph 中 State、"
                        "Node 和 Reducer 的作用，"
                        "并说明它们如何协作。"
                    )
                )
            ]
        }
    )

    print("\nRun status:")
    print(result["run_status"])

    if result["run_status"] == RunStatus.SUCCESS:
        print("\nFinal report:")
        print(result["final_report"])

        print("\nSources:")

        for source in result["sources"]:
            print(
                f"- {source.title}: {source.url}"
            )
    else:
        print("\nErrors:")

        for error in result.get("errors", []):
            print(
                f"- [{error.stage}] "
                f"{error.kind}: "
                f"{error.message}"
            )


if __name__ == "__main__":
    asyncio.run(main())

# initial_state = {
#     "messages": [
#         HumanMessage(
#             content=(
#                 "请解释 LangGraph 中 State、"
#                 "Node 和 Reducer 的作用，"
#                 "并说明它们如何协作。"
#             )
#         )
#     ]
# }

# print("Starting research graph...")

# final_state = None

# async for state in research_graph.astream(
#     initial_state,
#     stream_mode="values",
# ):
#     final_state = state

#     print(
#         "Current status:",
#         state.get("run_status"),
#     )

#     if state.get("research_brief"):
#         print("Research brief generated.")

#     if state.get("search_queries"):
#         print(
#             "Planned queries:",
#             len(state["search_queries"]),
#         )

#     if state.get("sources"):
#         print(
#             "Collected sources:",
#             len(state["sources"]),
#         )

#     if state.get("final_report"):
#         print("Final report generated.")

# result = final_state

# stream_mode ==""
# values
# 查看每一步完整 State

# updates
# 查看每个 Node 的局部更新
# 当前最推荐

# messages
# 展示 LLM 的逐 Token 输出

# custom
# 展示我们自己定义的业务进度

# debug
# 排查 Graph 内部执行



#测试2，问题固定，brief==问题，搜索结果使用tavily search，同时模型自己输出import asyncio

# from reliable_research.tools import (
#     tavily_search,
# )


# async def main() -> None:
#     sources = await tavily_search.ainvoke(
#         {
#             "query": (
#                 "LangGraph State Node Reducer"
#             )
#         }
#     )

#     for source in sources:
#         print("\nTitle:")
#         print(source.title)

#         print("URL:")
#         print(source.url)

#         print("Snippet:")
#         print(source.snippet[:300])


# if __name__ == "__main__":
#     asyncio.run(main())