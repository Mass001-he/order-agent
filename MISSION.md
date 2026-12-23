# Mission: 掌控 order-agent 的启动链路

## Why
用户正在独立维护 order-agent（基于 MCP 的点单助手）这条产线。真正的产出不是"读懂代码"，而是：下一次要加一个启动参数、换一个 LLM provider、接一个新的 MCP Server，或者线上启动时 MCP 连不上，都能立刻定位到该改哪一行、该看哪条日志。
启动链路是整条产线的第一段，也是故障最先暴露的地方——它没跑起来，后面的一切都不存在。

## Success looks like
- 能在不看代码的情况下，说出 `uv run order-agent` 到"你> "提示符之间的 18 个节点，并指出每个节点归属哪个文件
- 拿到一段启动日志，能判断卡在 uv 同步 / import 期 / 配置加载 / MCP 握手 / 工具装配 / 事件循环 哪一段
- 要新增一个 CLI 参数（如 `--dry-run`），能准确说出该在 `_build_parser` 和 `main` 的哪个位置插入，以及它如何影响模式判定
- 要接一个新的 MCP Server，能说出 mcp.json、ServerSpec 画像表、工具策略表三处各要改什么

## Constraints
- 起点按"从零讲"处理：uv 的 entry point 解析、Python import 期副作用、asyncio.run 与 async contextmanager 的语义都当作新知识讲透
- 产出偏好：逐行追踪调用链（函数级：签名 → 关键行 → 返回什么 → 解决了什么工程问题），而不是抽象时序图
- 必须有真实运行输出做锚点：讲到的每个节点都要能在 `--help` / `--check` / `--list-tools` / 默认模式的真实输出里找到对应
- 本节只覆盖到"程序就绪、等待用户输入"；用户输入后的执行阶段（AgentLoop.run → 工具调用 → 闸门）留到下一节

## Out of scope
- AgentLoop.run 之后的完整执行链路（模型如何决定调工具、八道闸门如何拦截、结果如何回填）
- LLM 重试网关的内部退避算法细节
- 生产部署（Docker、CI、密钥管理）
