# Reliable Deep Research

输入技术调研问题，系统拆分子任务、并发检索资料，汇总为带来源的中文报告。用户可以通过任务 ID 查询结果，在人工确认后继续执行，也可以重试失败任务。

## 本地演示

Windows 下使用 Python 3.12。在仓库根目录安装依赖，已有 .venv 和 .env 时可直接双击 start-local.cmd。浏览器打开 [研究工作台](http://127.0.0.1:8765/)。直接打开 [workspace.html](src/api/workspace.html) 可以离线切换三份样例、定位引用和导出 Markdown。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt pgserver==0.1.4
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

在 .env 配置 LLM_API_KEY、LLM_BASE_URL、LLM_MODEL、TAVILY_API_KEY 和 SEARCH_PROVIDER=tavily 后启动。演示启动器只监听本机，使用 %LOCALAPPDATA%\ReliableResearch\pgdata 保存独立的 PostgreSQL 数据，默认关闭 MCP。已运行时直接访问即可。前台启动时按 Ctrl+C 停止。真实研究调用模型和搜索接口，启用 LangSmith 时会记录追踪。

**两分钟演示**。先展示“并行状态合并”的历史结果，点正文引用查看对应来源。选择快速检索，勾选“搜索前确认简报”，提交后展示 waiting 和简报。确认后观察任务状态，刷新带 task 参数的页面可重新查询。导出报告后，打开 LangSmith 对照调用链。网络慢时可先讲历史实验。

## 路由与成本对照

在创建任务的 `config.configurable.research_mode` 中选择执行方式。默认 `deep` 走 Supervisor 调度。指定 `quick` 时直接执行最多两条搜索并生成报告。指定 `auto` 时，规划模型在生成简报的同一次调用中选择路径。快速搜索正常返回但没有来源时，自动模式转入深度调研。鉴权失败会直接报错。

```json
{"question":"解释 LangGraph 的 Reducer 如何合并并行更新","config":{"configurable":{"research_mode":"auto"}}}
```

在固定五题集上，使用 qwen3.8-flash 和 Tavily，三个版本各运行一次。下表是首次实验的完整记录汇总，按生成时的证据校验错误重新统计。三道 LangGraph 问题进入快速路径，两道开放问题进入深度路径。

| 工作流 | 平均 Token | 平均耗时 | 生成报告 | 完整成功 | 部分成功 |
|---|---:|---:|---:|---:|---:|
| 线性基线 | 2,670 | 16.52 秒 | 5/5 | 5 | 0 |
| 全部深度调研 | 48,417.8 | 163.76 秒 | 5/5 | 3 | 2 |
| 自动路由 | 19,077.8 | 89.51 秒 | 5/5 | 3 | 2 |

自动路由相对全深度方案减少 60.6% 的总 Token 和 45.3% 的累计耗时。线性基线在这组题上最省。计数只反映该次小样本运行，未人工核定事实正确率。四份部分成功报告都触发引用校验。修复后，报告模型可见的来源列表仅列出入选证据对应的编号，保留原编号便于对照返回的来源数组。

### 引用修复后的独立复测

复测沿用相同五题和模型，仅重跑自动路由，关闭 MCP，直接使用 Tavily。下表的耗时包含重试。五题均有报告，平均 19,920 Token、93.49 秒，4 题完整成功，1 题因检索连接异常部分成功。五题均通过引用编号及可见性检查。外部服务状态和模型输出会波动，复测与首次实验分别统计。

| 题目 | 路径 | 秒 | Token | 状态 |
|---|---|---:|---:|---|
| State、Node 与 Reducer | 快速 | 21.03 | 2,851 | 完整 |
| Checkpointer 与 Store | 快速 | 20.17 | 3,149 | 完整 |
| Conditional Edge、Command 与 Send | 快速 | 30.04 | 3,077 | 完整 |
| MCP 接入风险 | 深度 | 118.97 | 24,404 | 完整 |
| ClinVar 资料解读 | 深度 | 277.23 | 66,119 | 部分，检索连接异常 |

额外测试的 LangGraph 子图检查点问题未计入五题。压缩阶段连接失败后，系统保留证据并生成降级报告，耗时 196.03 秒，消耗 49,583 Token。六次复测的 Token 数均与 LangSmith 根记录一致。快速路径最多两条计划查询的限制另经模拟测试验证，单条请求重试会增加实际调用次数。

### 报告质量复核

首次实验的 15 份原始报告分别由 qwen3.8-flash 按同一量表评分，每项 1～5 分，各组取 5 题算术平均。评审调用的 Token 不计入研究成本。

| 工作流 | 完整性 | 证据支持度 | 引用正确性 | 连贯性 | 指令遵循 |
|---|---:|---:|---:|---:|---:|
| 线性 | 4.2 | 3.8 | 3.8 | 5.0 | 4.8 |
| 全深度 | 4.6 | 2.8 | 2.6 | 4.8 | 4.8 |
| 自动路由 | 4.6 | 3.4 | 3.4 | 5.0 | 4.6 |

评审器优先取报告引用的来源，保留原编号，每份最多 12 条，每条最多 900 字符。生成和评审使用同型号模型，分数受自评偏差、片段截断和样本量影响。未进行人工盲评。例子是 Checkpointer 报告引用了一个列举存储接口的片段来解释历史回溯，片段没有直接支持这一操作。编号存在与内容支持需要分别检查。

### 复现实验

在 src 目录运行以下 PowerShell 命令。使用真实模型与 Tavily，输出按运行目录隔离。未启用 LangSmith 时仍可从本地 JSONL 核对每题的模型和工具调用。

```powershell
$env:SEARCH_PROVIDER = "tavily"
$env:MCP_ENABLED = "false"
$dest = "evaluation/results/$(Get-Date -Format yyyyMMdd-HHmmss)"
foreach ($variant in "linear","reliable","adaptive") {
    python -m evaluation.run_evaluation --variant $variant --dataset evaluation/dataset_five.jsonl --output "$dest/$variant.jsonl"
}
python -m evaluation.run_fault_injection --output "$dest/faults.json"
python -m evaluation.score_saved "$dest" --prefix=
python -m evaluation.generate_comparison_report --skip-multi-agent --linear "$dest/linear.jsonl" --reliable "$dest/reliable.jsonl" --adaptive "$dest/adaptive.jsonl" --fault-results "$dest/faults.json" --json-output "$dest/summary.json" --markdown-output "$dest/report.md"
```

## 离线复现可靠性实验

安装依赖后，在仓库根目录执行以下命令，无需模型密钥或 PostgreSQL。

```bash
cd src
python -m pytest test -q
python -m evaluation.run_fault_injection
```

本地验证使用 Python 3.12 和临时 PostgreSQL 16.2。故障注入覆盖 7 种场景、12 项检查，使用模拟依赖，衡量控制流程和证据保留情况。

| 故障 | 对照组 | 可靠性策略 |
|---|---|---|
| 首次模型超时、工具连接失败、模型限流 | 各调用一次后失败 | 各在第 2 次调用成功 |
| 鉴权错误、未知工具 | 各调用一次后失败 | 同样立即停止 |
| 压缩持续超时、报告生成持续超时 | 未设置对照 | 两项均返回 partial 并保留证据 |

[故障实现](src/evaluation/fault_injection.py) · [任务重试测试](src/test/test_task_retry.py) · [服务入口](src/api/main.py)

### 任务重试如何避免重复生成报告

工作流检查点和业务任务表分开写入。若报告已保存到检查点，但更新任务表时超时，重试会沿用原线程，按以下顺序判断。

| 检查点状态 | 重试动作 |
|---|---|
| 存在待处理的人工中断 | 恢复 waiting 和中断信息，等待用户确认 |
| 仍有待执行节点 | 从检查点继续执行 |
| 已结束，状态为 success 或 partial 且报告非空 | 复用报告、来源和错误信息，仅补写任务表 |
| 其余情况 | 重新提交原问题 |

回归测试使用 LangGraph 内存检查点，模拟首次任务表写入超时。完整报告和降级报告各自只生成一次，任务表各尝试写入两次。

若读取检查点失败且任务表可写，任务标记为 failed，错误阶段为 checkpoint_read。后台任务依赖 API 进程。进程中止后可按下文步骤人工回收。

## 工程改动与验证依据

| 原有问题 | 改动及原因 | 如何验证 |
|---|---|---|
| Supervisor 使用 gather，但每轮只放行一个任务 | 默认允许两个独立任务并发，可设为 1 至 4。畸形委派和无效子任务返回值分别隔离，保留同批成功结果 | [工作流测试](src/test/test_research_workflow.py)让两个模拟搜索互相等待，单路执行无法通过 |
| 重试先把失败任务放回 pending，重复创建请求的后台执行器可能先抢到它 | 通过失败状态和观察到的 updated_at 一次更新为 running，确保重试走检查点路径 | [数据库联测](src/test/test_postgres_lifecycle.py)并发执行十次创建、抢占及重试，分别检查唯一性与旧版本冲突 |
| 主图有恢复接口，但缺少实际暂停点 | 规划后可选暂停。确认后继续，拒绝后停止，恢复时不会再次调用规划模型 | 测试覆盖默认流程、确认、拒绝、过期中断 ID 和重复请求 |
| 不同搜索的第一条结果可能共用同一个序号 ID | Tavily 缺少 ID 时按 URL 生成稳定摘要，避免不同网页共用引用编号。引用缺失或超出本次可见证据范围时保留报告并标记 partial | 工作流测试核对两个来源与证据片段的对应关系，并检查无引用及越界编号。编号检查无法证明文献支持结论 |
| 限制轮数仍允许单轮发出大量工具调用，SDK 也可能再重试 | 每个 Researcher 每轮默认最多执行 4 个工具调用，可设为 1 至 16。超限仍按调用 ID 返回错误。模型 SDK 重试关闭，由应用统一控制 | 检查超限返回、结束信号和离线故障注入结果 |
| 最高分证据过长时，同任务的短证据可能被其他任务挤掉 | 每个任务先选能放入剩余预算的最高分片段，再填充剩余空间 | [上下文测试](src/test/test_context_management.py)覆盖长短片段和极小预算 |
| 评测脚本可能复用同 ID 的旧问题，文档参数也已过期 | 复用前比较完整题目，命令显式指定五题文件和 --limit。故障注入未通过时返回非零退出码 | 比较实验时分别指定 --output，保留版本、模型和原始记录 |

### 在独立数据库验证

在虚拟环境中额外安装 `python -m pip install pgserver==0.1.4`，进入 src 后运行 `python -m pytest test/test_postgres_lifecycle.py -q`。该测试创建临时实例，实际执行 SQL、FastAPI 请求、检查点持久化与恢复。规划模型使用模拟响应。缺少 pgserver 时仅此项跳过。

### 人工确认和并发设置

向 `POST /research-tasks` 发送下方请求并提供新的 Idempotency-Key。默认关闭人工确认。

```json
{
  "question": "比较两种工作流的失败恢复方式",
  "config": {
    "configurable": {
      "require_brief_approval": true,
      "max_concurrent_researchers": 2,
      "max_tool_calls_per_round": 4
    }
  }
}
```

查询任务得到 waiting 后，查看 pending_interrupt.payload.research_brief。向对应任务的 /resume 提交 `{"decision":"approve","interrupt_id":"替换为返回的中断ID"}`。选择 reject 会结束本次研究并记录 review_brief 错误。过期中断 ID 返回 409。

### 中止后的手动恢复

先停止该库对应的所有执行进程。在 src 中运行 `python -m api.recover_task TASK_UUID`，核对任务状态和带时区的更新时间。对确认已中止的 pending 或 running 任务运行 `python -m api.recover_task TASK_UUID --stopped-at-version UPDATED_AT`。命令仅在版本匹配时标记失败。重启 API 后调用 /retry。该流程依赖人工确认原执行器已停止，外部工具调用仍可能重复。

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
- 语言、来源偏好、时间范围可写入研究问题。
- 运行配置可控制每轮并发数、工具调用上限和研究简报审批。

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
7. 按轮次、调用次数、上下文字符数与部分模型输出长度限制资源使用。费用上限仍需单独实现。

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
Main Graph: create brief -> [review brief] -> research supervisor -> write report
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
- [x] LangSmith API、任务执行、LangGraph、LLM 和 Tool 链路追踪。
- [x] 固定评测集、调用轨迹、Token/延迟统计和故障注入测试。

## 本地运行

项目采用 `src` 布局，下面的命令从仓库根目录执行。

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

环境变量优先于仓库根目录的 `.env`。仅在根目录文件不存在时回退到 `src/reliable_research/.env`。真实搜索需配置 `SEARCH_PROVIDER=tavily` 和 `TAVILY_API_KEY`。命令行评测可关闭 LangSmith，无需 PostgreSQL。启动 API 另需配置 `CHECKPOINT_DB_URI`。

```bash
PYTHONPATH=src uvicorn api.main:app --host 127.0.0.1 --port 8000
```

接口文档：`http://127.0.0.1:8000/docs`

主要接口：

| Method | Path | 作用 |
|---|---|---|
| `POST` | `/research-tasks` | 使用 `Idempotency-Key` 创建研究任务 |
| `GET` | `/research-tasks/{task_id}` | 查询状态、报告、来源和错误 |
| `POST` | `/research-tasks/{task_id}/retry` | 按检查点状态恢复失败任务或补写结果 |
| `POST` | `/research-tasks/{task_id}/resume` | 恢复等待人工输入的任务 |
| `GET` | `/health` | 服务健康检查 |

创建任务示例：

```bash
curl -X POST http://127.0.0.1:8000/research-tasks \
  -H 'Content-Type: application/json' \
  -H 'Idempotency-Key: demo-task-001' \
  -d '{"question":"解释 LangGraph Checkpointer 的作用"}'
```

## LangSmith 可观测性

如需上传运行 Trace，在 `.env` 中配置：

```bash
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your-langsmith-api-key
LANGSMITH_PROJECT=reliable-deep-research
```

未配置或将 `LANGSMITH_TRACING` 设为 `false` 时，业务逻辑仍可正常运行。
启用后，一次异步研究任务的主要 Trace 层级为：

```text
POST /research-tasks
└── worker.run_research_task
    └── reliable_research_graph
        ├── create_brief
        ├── research_supervisor
        │   └── researcher / model / tool runs
        └── write_report
```

API 在创建后台任务时会显式传递 LangSmith trace headers，因此 HTTP 请求结束后，后台任务仍可关联到原始请求。当前后台执行器是 FastAPI `BackgroundTasks`；若以后迁移到独立 Worker，需要把同一组 headers 放入队列消息，并在 Worker 中作为父 Trace 恢复。

## 测试与评估

不调用真实模型的单元测试：

```bash
cd src
python -m pytest test -q
```

固定评测集、架构变体和故障注入脚本位于 `src/evaluation/`。故障注入可离线执行。run_reliable_agent 使用真实模型和搜索服务，可能产生 API 费用。

```bash
cd src
python -m evaluation.run_fault_injection
python -m evaluation.run_reliable_agent --dataset evaluation/dataset_five.jsonl --limit 5
```

## 开发原则

- 先使用 Fake Model/Fake Tool 验证确定性逻辑，再连接真实服务。
- 追踪、指标和日志属于旁路能力，不得影响核心业务执行。
- 自动重试只用于可恢复错误，认证和配置错误快速失败。
- 高风险副作用操作必须在执行前进入审批节点。
- 网页和 MCP 返回内容均视为不可信数据。
- 不为了展示复杂度而增加不必要的 Agent、Tool 或 Middleware。

## 面试复习

### 60 秒项目介绍

我做了一个可恢复的技术调研服务。用户提交问题后，系统生成研究简报，可以先让用户审批。简单问题用两条计划查询直接搜集证据，复杂问题交给 Supervisor 拆分，再由多个 Researcher 并发检索。最后把筛选过的证据和来源编号交给模型写报告。项目里我重点处理了重复请求、失败恢复和调用成本。在 5 道固定问题上，自动路由相比全深度流程平均 Token 减少 60.6%，耗时减少 45.3%。线性基线仍然更省，所以我保留三种模式，并把内容完整性和引用正确性分开评估。

### 面试官可能追问什么

**为什么要多智能体？** 多个子问题可以分开搜集信息，Supervisor 根据已有结果决定是否补查。代价是每轮规划、工具回填和压缩都会增加调用次数。五题中三道聚焦单一文档集的问题走快速路径。全深度和自动路由完整性同为 4.6 分，线性为 4.2 分，样本不足以断言复杂流程普遍占优。

**你如何证明真的并发？** 原代码虽然使用 gather，但同时只放行一个任务。现在默认允许两个。测试让两个模拟搜索都到达同步点后才放行。若串行执行，第一个任务会等待超时。单个子任务异常独立收集，其他子任务结果仍参与汇总。[工作流测试](src/test/test_research_workflow.py)

**用户重复提交十次怎么办？** 客户端对同一次提交复用幂等键。数据库唯一约束配合 ON CONFLICT 避免重复插入，同键不同内容返回 409。执行器再以 pending 为条件更新为 running，只有拿到返回行的执行器运行图。十个并发创建和抢占已用独立 PostgreSQL 验证。外部工具成功后若进程在写检查点前退出，调用仍可能重复。[任务仓库](src/api/repository.py)

**为什么任务表和检查点都要存？** 任务表给客户端查状态，检查点保存图的执行位置。报告已保存但任务表写入超时时，重试先读取同一线程的检查点。若成功或降级报告已存在，只补写任务表。测试里报告生成一次，任务表尝试写两次。进程中止后的任务需要手动回收。[恢复测试](src/test/test_task_retry.py)

**人工审批会重新规划吗？** 审批节点与规划节点分开。interrupt 暂停后保存中断 ID，恢复时用同一 thread_id 传入 Command。过期 ID 会被拒绝，审批通过后继续研究，拒绝则结束。重放审批节点时不会重新调用规划模型。[主图](src/reliable_research/graph.py)

**怎样判断引用可靠？** 同一搜索排名在不同查询里可能代表不同网页，所以缺少来源 ID 时根据 URL 生成标识。报告只展示入选证据对应的编号，并检查报告是否引用可用编号。评审器再看具体片段能否支持结论。改进方向是对关键主张逐条人工复核，记录支持、矛盾、证据不足三类标签。

**5/5 是什么意思？** 首次自动路由实验 5 题都有报告，3 题完整成功，2 题因引用问题部分成功。修复后另跑一轮，4 题完整成功，1 题因连接异常降级。7 种故障场景对应 12 项离线检查，统计口径与真实五题实验分开。

**简历可用表述**

基于 LangGraph 实现快速检索与多智能体调研双路径，在规划阶段完成路由选择。使用 qwen3.8-flash 与 Tavily 在固定 5 题上对照测试，相较全深度流程平均 Token 消耗下降 60.6%，平均耗时下降 45.3%。通过 PostgreSQL 条件更新、检查点结果复用和故障注入验证并发抢占与失败恢复。

## 30 题分层开发集

[查看题库](src/evaluation/dataset_thirty.jsonl)。概念、对比、多来源综合、工程设计、证据不足各 6 题。每题包含预期要点、难度、评估维度和优先来源类型。题目与早期样本存在主题重合，用于开发诊断。已完成格式、分组和唯一性验证。原五题结果不能外推至这套题库。

如需控制用量，可在 src 目录使用 --case-id 选择单题。下方命令会调用真实服务，未包含在离线测试中。

```powershell
python -m evaluation.run_evaluation --dataset evaluation/dataset_thirty.jsonl --variant adaptive --case-id concept-rrf --output evaluation/results/thirty_adaptive.jsonl
```
