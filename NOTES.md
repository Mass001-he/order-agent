# 教学笔记

## 用户偏好（来自 2026-12-22 的访谈）

- 起点声明为"从零讲"：不默认对方熟悉 uv 的项目脚本机制、Python import 期副作用、`asyncio.run` / async contextmanager 语义。但 Python 语法本身不需要解释——"从零"限定在**工程约定**层面。
- 产出偏好：**逐行追踪调用链**（函数粒度：签名 → 关键行 → 返回值 → 解决什么工程问题 → 实测证据），而不是纯时序图。
- 必须跑真命令做对照：讲到的每个节点都要能落到 `--help` / `--check` / `--list-tools` / 默认模式 banner 的真实输出上。
- 四个动机全选了：自己改链路 / 讲清架构 / 排障 / 为执行阶段铺路 → 每节都要同时服务"改"和"讲"。

## 教学约束

- 每节课只教一件事，几分钟内能读完。
- 每个非显然的结论都给代码锚点（file:line），可点开核对。
- 优先用真实报错做教材：2026-12-22 采集到的 `httpx2.ConnectTimeout → CancelledError → 降级为只用本地工具` 链路，是现成的排障教材。
- 下一节的入口已铺好：`AgentLoop.run` 与 runtime 的八道闸门。

## 术语纪律

统一用 [GLOSSARY.md](./GLOSSARY.md) 里的词。注意三处专有说法，不要混用：

- **闸门** 专指 `runtime/executor.py` 的八道检查，不指任何别的检查。
- **策略表** 专指 `mcp/setup.py` 的 `_TOOL_POLICY`（远端工具 → 治理策略）。
- **快照** 分两种：`ToolSnapshot`（模型可见的工具集合）与"配置快照"（`Settings` 在进程内的只读副本）。

## 已采集的真实证据（2026-12-22）

| 命令 | 结果 |
| - | - |
| `uv run order-agent --help` | argparse 帮助，退出码 0 |
| `uv run order-agent --check` | `LLM provider: deepseek (model: deepseek-v4-flash, base_url: https://api.deepseek.com)` |
| `uv run order-agent --list-tools` | 首跑：MCP ConnectTimeout → 降级 → 只挂 2 个本地工具；复跑：挂 10 个工具（8 远端 + 2 本地） |
| `uv run order-agent`（喂 exit） | banner 打印 10 个工具、3 项权限，随后进入 `你> ` 提示符 |

网络不稳定会让 `my-coffee` 时连时断——**这正好是排障教材**：同一条命令的两次输出差异，就是降级分支的实证。

## 第 2 单元访谈（2026-12-29）

- 新主题：治理环节（ResultGovernor）、审计（audit）、追踪（trace）——怎么搭建、怎么存储、怎么分别查询。
- 卡点自评：**三个都糊，需要从全景图重来**（不要从任何单一模块开始钻代码）。
- 学习终点四项全选：造数据 / 查审计（按 trace_id 回放）/ 查 trace（span 时间线）/ 改代码（加治理规则、审计点、span）。
- 数据现状：只跑过 `--check` / `--list-tools`；`var/` 原先只有 `approvals.db`，没有 `audit.db`；`.env` 无 `AUDIT_*` / `TRACE_*` 覆盖项。
- 推进方式：**先实操造数据，再回读代码**（第一课就要产出真实文件，后面的课都以真数据开场）。
- 教学策略：第 2 课做"全景图 + 第一份数据"；之后每课只啃一层（audit 存 → audit 查 → trace → 回连治理），保持短课。
- 注意：0001 课已 1494 行；本单元课件控制在 300–500 行以内，避免再次信息过载。

## 第 2 单元真实证据（2026-12-29 实跑）

命令：`uv run order-agent --local-only --trace-dump var/trace-dump.json`
输入：「请查询我所在的城市和区域，以及我的饮品偏好」后 `exit`。

| 产物 / 观察 | 实测结果 |
| - | - |
| 挂载工具 | 4 个本地工具：`local_get_user_location`, `local_get_drink_preference`, `local_transfer`, `finish_task` |
| 工具调用 | 2 次只读调用，`tool_success`，call_id `call_00_k9XD…` / `call_01_8ku1…` |
| `var/audit.db` | 53248 bytes；`audit_decisions` 10 行、`audit_executions` 4 行（2 execution_id × start/end） |
| 决策点分布 | model_tool_call 2、gate_check 2、result_governance 2、context_write 2、termination 2（defer CONTINUE + accept NATURAL_STOP） |
| 执行记录 | start=status running；end=status success，raw_size 71 / 128，duration_ms 0 |
| `var/trace-dump.json` | 14496 bytes；`span_count=25`；names：model_call 2、decision 10、execution_attempt 4、result_governance 2、tool_dispatch 1、context_write 1、turn 2、termination 2、agent_run 1 |
| trace_id | 全链唯一 `cbc49c80019d42a4a8f670b5da5a5aa3`（同一次会话） |
| 首条 span | `model_call` round 1, ok, 912ms, attrs `{model: deepseek-v4-flash, stop_reason: tool_use}` |

## 代码变更：治理装配重构（2026-12-29 用户手改）

- `_build_governance` 从 `main.py` 拆到新模块 `src/order_agent/governance.py::build_governance`（governance.py:120-188），返回值由 4 元组改为 `GovernanceStack` 数据类（governance.py:83-117，含 `flush()` 99-108、`dump_trace()` 110-117）。
- `_export_trace_dump` 改名为 `export_trace_dump` 搬到 governance.py:52-80；`_derive_decision_spool_path` 搬到 `audit/spool.py:147-161`（`derive_decision_spool_path`，audit 包重新导出）。
- `main.py` 1101 → 980 行，相关行号整体前移：`build_governance` import 在 65、调用在 741；注入 toolchain 747-756；注入 AgentLoopOptions 779-798（governor 790）；收尾 `stack.flush()` 804 / `stack.dump_trace()` 806；默认审计库路径 487-501；`--trace-dump` 自动开 trace 894-896；审计 spool 路径生成 942-954。
- 测试 `tests/test_governance_hardening.py` 已同步（21 passed）；行为与实测数字（10 / 4 / 25）不变。
- 第 2 课、速查地图、术语表已按新锚点重写；`GovernanceStack` 已加入术语表。
