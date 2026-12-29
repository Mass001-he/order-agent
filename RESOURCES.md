# order-agent 学习 Resources

## Knowledge

- [uv 官方文档：Configuring projects（entry points / 可编辑安装）](https://docs.astral.sh/uv/concepts/projects/config/)
  说明 `[project.scripts]` 如何声明控制台脚本、entry point 表为何要求先定义构建系统，以及 uv 默认以**可编辑模式**安装项目本体（`uv sync` / `uv run` 都会这样）。Use for: 讲清 `uv run order-agent` 如何解析出 `order_agent.main:main`。
- [uv 官方文档：Working on projects](https://docs.astral.sh/uv/concepts/projects/)
  `uv sync` / `uv run` / `uv lock` 的职责边界与锁文件语义。Use for: 解释"每次 uv run 都会先确认环境与 uv.lock 一致"这一步。
- [Python 官方文档：The import system（参考手册）](https://docs.python.org/3/reference/import.html)
  `sys.modules` 缓存、模块代码只执行一次、父包先于子包被导入等导入语义的权威依据。Use for: 解释"为什么导入 `config` 模块时 `.env` 就已经生效"，以及 import 链的顺序。
- [Python 官方文档：asyncio — Runners](https://docs.python.org/3/library/asyncio-runner.html)
  `asyncio.run()` 会新建事件循环、跑完协程后关闭循环，且同一线程内不能嵌套调用。Use for: 讲清"整个会话共用一个事件循环"与 Ctrl+C 的中断语义。
- [Python 官方文档：contextlib（asynccontextmanager / AsyncExitStack）](https://docs.python.org/3/library/contextlib.html)
  `async with` 上下文管理器的生命周期与 `AsyncExitStack.enter_async_context` 的资源栈语义。Use for: 解释 `toolchain_session` 为什么能保证 MCP 连接活到整轮对话结束。
- [Python 官方文档：functools.lru_cache](https://docs.python.org/3/library/functools.html#functools.lru_cache)
  缓存包装函数的语义与命中条件。Use for: 解释 `get_settings()` 为何只在进程内构造一次 `Settings`。
- [Python 官方文档：argparse](https://docs.python.org/3/library/argparse.html)
  互斥组（`add_mutually_exclusive_group`）与 `parse_args` 的行为。Use for: 解释 `--chat-only / --local-only / --mcp-only` 为何不能同时给。
- [MCP 官方规范：Lifecycle](https://modelcontextprotocol.io/specification/2026-07-28/basic/lifecycle)
  协议版本协商：**modern** 版本每个请求自带 `_meta`，不再有 `initialize` 握手；`2025-11-25` 及更早为 **legacy**，靠 `initialize` 握手建立会话；双栈服务端两者都支持。Use for: 解释本项目 `session.initialize()` 属于 legacy 握手路径，以及未来 MCP SDK 升级时的兼容风险。
- [MCP 官方规范：Transports — Streamable HTTP](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http)
  Streamable HTTP 传输的请求/响应形状与 `MCP-Protocol-Version` 头。Use for: 排查 MCP 连接层问题。
- [python-dotenv 文档](https://pypi.org/project/python-dotenv/)
  `load_dotenv(dotenv_path=..., override=True)` 的覆盖语义——这正是本项目 `.env` 能覆盖进程环境变量的原因。Use for: 讲清配置加载优先级。
- [SQLite 官方文档：CREATE TRIGGER](https://www.sqlite.org/lang_createtrigger.html)
  BEFORE UPDATE / DELETE 触发器与 `RAISE(ABORT, ...)` 的语义。Use for: 解释 `audit_decisions` / `audit_executions` 的 append-only 强制（audit/schema.sql:77-99）。
- [SQLite 官方文档：Write-Ahead Logging](https://www.sqlite.org/wal.html)
  WAL 模式的读写并发与持久性语义。Use for: 解释 `SqliteAuditStore` 的 `PRAGMA journal_mode=WAL`（audit/store.py:196-201）。
- [Python 官方文档：sqlite3](https://docs.python.org/3/library/sqlite3.html)
  标准库连接、row_factory、参数化查询与事务语义。Use for: 教 `SqliteAuditStore` 与裸 SQL 查询 audit.db。
- [OpenTelemetry 文档：Traces](https://opentelemetry.io/docs/concepts/signals/traces/)
  trace / span / attribute 的概念模型。Use for: 说明本项目 trace 设计（只存摘要、旁路不干预）与行业概念的对应关系，不是项目实现依据。

## Wisdom (Communities)

- [modelcontextprotocol/python-sdk（官方 SDK 仓库与 Issues）](https://github.com/modelcontextprotocol/python-sdk)
  MCP SDK 2.x 的行为变更、CancelledError 断连表现、httpx2 迁移等问题的第一手讨论。Use for: 遇到连接层怪现象时先搜这里。
- [astral-sh/uv（官方仓库 Discussions）](https://github.com/astral-sh/uv)
  `uv run` 的环境同步行为、Windows 上的锁文件与进程占用问题。Use for: 排查 `uv run` 卡在同步阶段。
- [modelcontextprotocol.io 文档站](https://modelcontextprotocol.io/)
  协议规范与各语言 SDK 的索引入口。Use for: 需要确认协议细节时回到一手来源。

## Gaps

- **中文高质量 MCP 协议实战资料稀缺**：官方规范尚无中文版，第三方解读质量参差。本工作区目前的策略是"一手规范 + 真实运行日志"自建素材，不依赖二手中文教程。
- **uv 在 Windows + PowerShell 下的行为缺少系统化文档**：`uv run` 触发 stderr 输出时被 PowerShell 判成 NativeCommandError 这类问题，目前只能靠实测规避（设置 `PYTHONIOENCODING`、用 `2>$null` 重定向）。
- **本项目 audit / trace 的设计依据只存在于源码注释**：没有外部文章或规范可引。教学以源码 file:line + 实测输出为一等证据；OpenTelemetry 只作概念参照。
