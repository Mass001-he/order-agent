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
