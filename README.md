# Reliable Deep Research

一个以可靠性、可恢复性和可评测性为核心的 LangGraph Research Agent 学习项目。

本项目不会直接复制 Open Deep Research，而是从最小工作流开始，逐步实现 Tool Calling、Researcher 子图、Supervisor 并行调度、错误隔离、持久化和引用验证。每增加一个能力，都需要对应的测试和可测量结果。

## 业务目标

用户输入一个开放式研究问题后，系统应当：

1. 将用户问题转换为明确的研究任务。
2. 将复杂任务拆分成可以独立执行的研究子任务。
3. 使用受控工具收集公开资料或内部资料。
4. 在部分工具或研究子任务失败时保留成功结果。
5. 生成带可验证来源的中文研究报告。
6. 明确标记任务是完整成功、部分成功还是失败。

## 第一版使用场景

第一版聚焦技术调研，例如：

- 比较两个 Agent 框架的架构与适用场景。
- 研究某个开源项目的技术设计和工程限制。
- 汇总某项技术的官方文档、实现方案与生产实践。

第一版不包含：

- 任意 Shell 或 Python 代码执行。
- 文件写入、删除等高风险工具。
- 自动发送邮件、修改数据库或创建外部工单。
- 无限制的自主运行。

## 输入与输出

### 输入

- 用户研究问题。
- 可选的语言、来源偏好、时间范围和研究预算。
- 运行配置，例如最大研究轮数、最大并发数和允许使用的工具。

### 输出

- Markdown 格式研究报告。
- 结构化来源列表。
- 研究任务和工具调用的执行状态。
- 错误与降级信息。
- `success`、`partial` 或 `failed` 运行状态。

## 成功标准

项目将使用固定评测集衡量以下指标：

| 指标 | 第一阶段目标 |
|---|---:|
| 简单任务完成率 | >= 90% |
| 部分子任务失败时的报告生成率 | >= 80% |
| 重要结论的引用覆盖率 | >= 90% |
| 引用 URL 格式有效率 | 100% |
| 未知工具调用的可控失败率 | 100% |
| 单次研究最大循环 | 必须受配置硬限制 |

这些目标会随着真实评测结果调整，README 中不预先宣称尚未验证的性能。

## 可靠性原则

1. 错误使用结构化类型表示，不将所有异常简单转换成普通字符串。
2. 一个 Researcher 失败不能自动丢弃同批次其他 Researcher 的成功结果。
3. 自动重试只用于可恢复错误，例如超时和限流。
4. 认证、权限和无效配置错误应立即显式失败。
5. 压缩失败时必须保留可用的原始研究结果。
6. 最终报告失败时不能删除仍可用于恢复的中间结果。
7. 所有并发、循环、Token 和费用都必须有预算上限。

## 安全边界

- 默认只开放只读研究工具。
- Tool Schema、权限和执行逻辑由系统控制，模型不能获得密钥。
- MCP 工具通过显式白名单加载。
- 网页和工具返回值均视为不可信数据，不得把其中的指令当作系统指令执行。
- 未来如加入有副作用的工具，必须增加人工审批或策略授权。
- 未来如加入代码执行，必须使用隔离 Sandbox。

## 系统架构

```text
FastAPI Task API
       |
       v
Main Graph: create brief -> research supervisor -> write report
                         |
                         v
Supervisor Subgraph: plan -> dispatch researchers -> aggregate
                                      |
                                      v
Researcher Subgraph: model -> tools -> model -> compress
```

- Main Graph 负责研究简报和最终报告。
- Supervisor 负责动态拆分、预算控制、研究者调度和结果汇总。
- Researcher 通过 Tool Calling 使用 Tavily、本地工具或 MCP 工具。
- PostgreSQL 同时保存业务任务记录和 LangGraph Checkpoint。
- FastAPI 提供幂等创建、状态查询、失败重试和中断恢复接口。

## 已实现能力

- [x] Main / Supervisor / Researcher 三层 LangGraph 工作流。
- [x] Tool Calling、ToolMessage 回填、循环和终止控制。
- [x] Tavily 搜索、本地工具及 MCP 工具动态发现和白名单。
- [x] 结构化错误、超时、指数退避、失败隔离和报告降级。
- [x] Evidence 去重、来源排序和上下文预算控制。
- [x] PostgreSQL Checkpointer、`thread_id` 恢复和 Human-in-the-loop。
- [x] FastAPI 异步任务接口、Idempotency-Key 和原子任务抢占。
- [x] 固定评测集、调用轨迹、Token/延迟统计和故障注入测试。

## 本地运行

项目采用 `src` 布局，下面的命令从仓库根目录执行。

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

在 `.env` 中填写模型、Tavily 和 PostgreSQL 配置，然后启动 API：

```bash
PYTHONPATH=src uvicorn api.main:app --host 127.0.0.1 --port 8000
```

接口文档：`http://127.0.0.1:8000/docs`

主要接口：

| Method | Path | 作用 |
|---|---|---|
| `POST` | `/research-tasks` | 使用 `Idempotency-Key` 创建研究任务 |
| `GET` | `/research-tasks/{task_id}` | 查询状态、报告、来源和错误 |
| `POST` | `/research-tasks/{task_id}/retry` | 从未完成 Checkpoint 重试失败任务 |
| `POST` | `/research-tasks/{task_id}/resume` | 恢复等待人工输入的任务 |
| `GET` | `/health` | 服务健康检查 |

创建任务示例：

```bash
curl -X POST http://127.0.0.1:8000/research-tasks \
  -H 'Content-Type: application/json' \
  -H 'Idempotency-Key: demo-task-001' \
  -d '{"question":"解释 LangGraph Checkpointer 的作用"}'
```

## 测试与评估

不调用真实模型的单元测试：

```bash
cd src
python -m pytest -q
```

固定评测集、架构变体和故障注入脚本位于 `src/evaluation/`。真实评估会调用配置的模型和搜索服务，可能产生 API 费用。

```bash
cd src
python -m evaluation.run_fault_injection
python -m evaluation.run_reliable_agent --max-cases 5
```

## 开发原则

- 先使用 Fake Model/Fake Tool 验证确定性逻辑，再连接真实服务。
- 追踪、指标和日志属于旁路能力，不得影响核心业务执行。
- 自动重试只用于可恢复错误，认证和配置错误快速失败。
- 高风险副作用操作必须在执行前进入审批节点。
- 网页和 MCP 返回内容均视为不可信数据。
- 不为了展示复杂度而增加不必要的 Agent、Tool 或 Middleware。
