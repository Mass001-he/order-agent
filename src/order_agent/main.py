"""order-agent 命令行入口。

四种对话模式（互斥）：

- 默认：挂载本地工具 + MCP 工具，用真实 LLM 跑 AgentLoop
- --local-only：只挂载本地工具，不连 MCP（离线调试最快）
- --mcp-only：只连接 MCP 工具，不挂本地工具
- --chat-only：纯对话模式，不接任何工具

其它参数：
- --check / --check --ping：检查配置、验证连通性
- --list-tools：连上 MCP 并列出本次挂载的工具
- --provider / --model：临时切换 LLM（不写回 .env）
- --allow-permission：权限白名单，可重复
- --user-id：会话用户标识
- --tenant-id：会话租户标识（决定转账工具操作哪个租户的账户）
- --mcp-config：MCP 配置文件路径
- --enable-shell：挂载教学载体 local_shell（默认不挂）
- --enable-fs-tools：挂载只读文件工具（默认不挂）
- --approval-db：审批记录库路径（SQLite 开发用，生产建议 PostgreSQL）
- --audit-db：审计记录库路径（SQLite 开发用，生产建议 PostgreSQL）
- --trace-dump：会话结束时把内存 trace span 导出为 JSON 文件（自动开启 trace）
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import signal
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from .agent.events import (
    AgentEvent,
    MessageDiscarded,
    MessageEnd,
    MessageUpdate,
)
from .agent.guard import LoopGuard, MaxRoundsGuard
from .agent.loop import AgentLoop
from .agent.options import AgentLoopOptions
from .agent.progress import ProgressGuard
from .agent.prompts import DEFAULT_SYSTEM_PROMPT, SYSTEM_PROMPT
from .approvals import (
    ApprovalStore,
    GateDecisionInfo,
    SqliteApprovalStore,
    StoreBackedGate,
)
from .audit import (
    AuditSpool,
    AuditStore,
    DecisionAuditor,
    ExecutionAuditor,
    SqliteAuditStore,
    StoreDecisionAuditSink,
    StoreExecutionAuditSink,
)
from .config import (
    PROJECT_ROOT,
    SUPPORTED_PROVIDERS,
    ConfigurationError,
    Settings,
    active_env_file,
    get_settings,
)
from .llm import (
    ChatDelta,
    LLMError,
    LLMQuotaExceeded,
    Message,
    build_quota,
    create_llm,
)
from .mcp.config import (
    ServerSpec,
    apply_disabled_servers,
    load_server_specs,
    parse_disabled_servers,
)
from .mcp.connection import DEFAULT_CONFIG_PATH
from .permissions import merge_allowlists
from .runtime.contracts import ToolCall
from .runtime.governor import ResultGovernor
from .runtime.registry import ToolDefinition
from .toolchain import ToolChain, ToolchainOptions, toolchain_session
from .trace import (
    InMemoryRawPayloadStore,
    InMemoryTraceSink,
    NoopTraceSink,
    RawPayloadStore,
    TraceSink,
)

# 结束对话的关键词
EXIT_WORDS = frozenset({"exit", "quit", "q"})

# 重置会话的命令：清空历史与配额账本
RESET_COMMAND = "/reset"

# 横幅里最多展示几个工具名
BANNER_TOOL_LIMIT = 8


def _build_parser() -> argparse.ArgumentParser:
    """构造命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        prog="order-agent",
        description="基于 MCP 的智能点单助手",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="检查配置与 LLM provider 是否就绪",
    )
    parser.add_argument(
        "--ping",
        action="store_true",
        help="配合 --check 发一条真实请求，验证 LLM 是否可用",
    )
    parser.add_argument(
        "--list-tools",
        action="store_true",
        dest="list_tools",
        help="连上 MCP 并列出本次挂载的工具",
    )

    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--chat-only",
        action="store_true",
        dest="chat_only",
        help="纯对话模式，不接任何工具",
    )
    modes.add_argument(
        "--local-only",
        action="store_true",
        dest="local_only",
        help="只挂载本地工具，不连 MCP",
    )
    modes.add_argument(
        "--mcp-only",
        action="store_true",
        dest="mcp_only",
        help="只连接 MCP 工具，不挂本地工具",
    )

    parser.add_argument(
        "--provider",
        metavar="NAME",
        help="临时覆盖 LLM_PROVIDER（不写回 .env）",
    )
    parser.add_argument(
        "--model",
        metavar="NAME",
        help="临时覆盖当前 provider 的 model（不写回 .env）",
    )
    parser.add_argument(
        "--allow-permission",
        metavar="PERM",
        action="append",
        dest="allow_permission",
        help="权限白名单，可重复；不给则按已挂载工具的声明全量授予",
    )
    parser.add_argument(
        "--user-id",
        metavar="ID",
        dest="user_id",
        help="会话用户标识，决定本地画像工具查谁的画像",
    )
    parser.add_argument(
        "--tenant-id",
        metavar="ID",
        dest="tenant_id",
        help="会话租户标识，决定转账工具操作哪个租户的账户（默认读 AGENT_TENANT_ID）",
    )
    parser.add_argument(
        "--mcp-config",
        metavar="PATH",
        dest="mcp_config",
        default=str(DEFAULT_CONFIG_PATH),
        help=f"MCP 配置文件路径（默认 {DEFAULT_CONFIG_PATH}）",
    )
    parser.add_argument(
        "--enable-shell",
        action="store_true",
        dest="enable_shell",
        help="挂载 local_shell 教学载体工具（默认不挂载）",
    )
    parser.add_argument(
        "--enable-fs-tools",
        action="store_true",
        dest="enable_fs_tools",
        help="挂载只读文件工具 local_fs_read/local_fs_list/local_fs_grep（默认不挂载）",
    )
    parser.add_argument(
        "--approval-db",
        metavar="PATH",
        dest="approval_db",
        help="审批记录库路径（默认读 APPROVAL_DB_PATH，留空用项目根 var/approvals.db）",
    )
    parser.add_argument(
        "--audit-db",
        metavar="PATH",
        dest="audit_db",
        help="审计记录库路径（默认读 AUDIT_DB_PATH，留空用项目根 var/audit.db）",
    )
    parser.add_argument(
        "--trace-dump",
        metavar="PATH",
        dest="trace_dump",
        help="会话结束时把内存 trace span 导出为 JSON 文件（自动开启 trace）",
    )
    return parser


def _apply_overrides(
    settings: Settings,
    provider: str | None,
    model: str | None,
) -> Settings:
    """应用命令行临时覆盖，返回新的 Settings（不写回 .env）。"""
    updates: dict[str, Any] = {}
    target = settings.provider

    if provider:
        target = provider.strip().lower()
        if target not in SUPPORTED_PROVIDERS:
            raise ValueError(
                f"未知的 provider={provider!r}，"
                f"可选值：{' / '.join(SUPPORTED_PROVIDERS)}"
            )
        updates["llm_provider"] = target

    if model:
        updates[f"{target}_model"] = model

    if not updates:
        return settings
    return settings.model_copy(update=updates)


def _guard_console_encoding() -> None:
    """让控制台遇到无法编码的字符时不崩溃。

    远端 MCP 工具的描述里可能有 GBK 编码不了的符号（例如 ⚠），
    直接 print 会抛 UnicodeEncodeError 把整个会话带崩；
    这里把编码错误改成替换字符。
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(errors="replace")
        except (OSError, ValueError):  # pragma: no cover - 取决于终端实现
            pass


def _notice(message: str) -> None:
    """打印一条不影响流程的提示。"""
    print(f"[提示] {message}")


def _check(settings: Settings) -> None:
    """打印当前 LLM provider 的配置状态；失败也不阻塞进程。"""
    try:
        _, base_url, model = settings.resolve_llm()
    except (ConfigurationError, ValueError) as exc:
        print(f"LLM: FAILED: {exc}")
        return

    print(
        f"LLM provider: {settings.provider} "
        f"(model: {model}, base_url: {base_url})"
    )


async def _ping(settings: Settings) -> None:
    """发一条真实请求，验证 LLM 是否真的可用。"""
    try:
        llm = create_llm(settings)
    except (ConfigurationError, ValueError, NotImplementedError) as exc:
        print(f"LLM ping: FAILED: {exc}")
        return

    start = time.perf_counter()
    try:
        resp = await llm.complete([{"role": "user", "content": "ping"}])
    except LLMError as exc:
        print(f"LLM ping: FAILED: {exc}")
        return
    finally:
        await llm.aclose()

    latency_ms = (time.perf_counter() - start) * 1000
    if not resp.content or not resp.content.strip():
        print("LLM ping: FAILED: 返回内容为空")
        return
    print(f"LLM ping: ok (latency {latency_ms:.0f}ms)")


async def _chat(settings: Settings) -> None:
    """纯对话模式：不接工具，直接与 LLM 多轮对话。"""
    quota = build_quota(settings)
    llm = create_llm(settings, quota=quota)
    history: list[Message] = [{"role": "system", "content": SYSTEM_PROMPT}]

    print(f"已连接 provider={settings.provider} model={llm.model}，输入 exit 退出。")
    try:
        while True:
            try:
                user_input = input("\n你> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if user_input.lower() in EXIT_WORDS:
                break
            if user_input == RESET_COMMAND:
                history = [{"role": "system", "content": SYSTEM_PROMPT}]
                quota.reset_session()
                print("已重置会话。")
                continue
            if not user_input:
                continue

            # 一次用户输入 = 一个轮次：轮次级配额清零（会话级保留）
            quota.begin_turn()

            messages = history + [{"role": "user", "content": user_input}]
            printed = False
            reply: str | None = None
            try:
                async for event in llm.astream(messages):
                    if isinstance(event, ChatDelta):
                        if not printed:
                            print("助手> ", end="", flush=True)
                            printed = True
                        print(event.content, end="", flush=True)
                    else:
                        reply = event.response.content
            except LLMQuotaExceeded as exc:
                if printed:
                    print()
                print(f"配额不足: {exc}（输入 {RESET_COMMAND} 可开启新会话）")
                continue
            except LLMError as exc:
                if printed:
                    print()
                print(f"LLM 调用失败: {exc}")
                continue

            if printed:
                print()
            else:
                print(f"助手> {reply or ''}")
            history.append({"role": "user", "content": user_input})
            history.append({"role": "assistant", "content": reply or ""})
    finally:
        await llm.aclose()

    print("bye")


def _load_specs(
    config_path: str,
    disabled_servers: frozenset[str] = frozenset(),
) -> tuple[ServerSpec, ...]:
    """读取 MCP 配置。

    Args:
        config_path: 配置文件路径。
        disabled_servers: 额外禁用的 Server 名（来自环境变量）。

    Returns:
        规范化后的 ServerSpec 列表。

    Raises:
        ConfigurationError: 配置文件不存在或不合法。
    """
    try:
        specs = load_server_specs(config_path)
    except RuntimeError as exc:
        raise ConfigurationError(f"MCP 配置错误: {exc}") from exc
    return apply_disabled_servers(specs, disabled_servers)


def _load_specs_or_degrade(
    options: ToolchainOptions,
    mcp_config_path: str,
) -> tuple[ServerSpec, ...] | None:
    """按选项读取 MCP 配置；配置不合法时按是否允许降级处理。

    Returns:
        ServerSpec 列表；None 表示配置错误且不允许降级（已打印错误，调用方结束）。
    """
    if not options.include_mcp:
        return ()
    try:
        return _load_specs(mcp_config_path, options.disabled_servers)
    except ConfigurationError as exc:
        if not options.include_local:
            print(f"配置错误: {exc}")
            return None
        _notice(f"{exc}（本次降级为只用本地工具）")
        return ()


class _PromptState:
    """审批/确认提示的阻塞状态：SIGINT 处理器据此决定是否打断 input()。"""

    __slots__ = ("active",)

    def __init__(self) -> None:
        self.active = False


def _prompt_input(prompting: _PromptState, text: str) -> str:
    """在审批提示期读一行输入，期间标记 prompting.active。

    SIGINT 处理器靠 active 判断 Ctrl+C 是否发生在 input() 阻塞期，
    以便抛 KeyboardInterrupt 打断它（否则 PEP 475 会自动重试 input）。

    Args:
        prompting: 审批提示状态。
        text: 提示文案。

    Returns:
        去除首尾空白的输入；EOF / 被 Ctrl+C 打断时返回空串。
    """
    prompting.active = True
    try:
        return input(text).strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return ""
    finally:
        prompting.active = False


def _make_prompter(prompting: _PromptState):
    """构造落库 gate 的交互提示函数。

    审批与确认通道合并为一次交互；shell 命令被分类为 dangerous 时
    要求输入大写 YES 才能放行。

    Args:
        prompting: 审批提示状态（供 SIGINT 处理器判断是否在 input() 中）。

    Returns:
        (调用, 工具, 展示信息) -> 是否同意 的可调用对象。
    """

    def prompt(
        call: ToolCall,
        tool: ToolDefinition,
        info: GateDecisionInfo,
    ) -> bool:
        labels: list[str] = []
        if "approval" in info.channels:
            labels.append("高风险操作")
        if "confirmation" in info.channels:
            labels.append("不可逆操作")
        if info.classification == "dangerous":
            labels.append("危险命令")
        label = " / ".join(labels) or "操作"

        print(f"\n[{label}] {tool.name}（{tool.description or '无描述'}）")
        if info.classification is not None:
            rule = f"（规则 {info.matched_rule}）" if info.matched_rule else ""
            print(f"命令分类：{info.classification}{rule}")
        print(f"参数：{json.dumps(call.arguments, ensure_ascii=False, default=str)}")
        print(f"参数指纹：{info.args_digest[:12]}")
        if info.classification == "dangerous":
            return _prompt_input(prompting, "危险命令：请输入 YES 确认执行？") == "YES"
        answer = _prompt_input(prompting, "确认执行？(y/N) ").lower()
        return answer in ("y", "yes")

    return prompt


def _resolve_approval_db_path(
    args_db: str | None,
    settings: Settings,
) -> Path:
    """按优先级决定审批库路径：命令行 > .env > 项目根 var/approvals.db。"""
    if args_db:
        return Path(args_db)
    configured = (settings.approval_db_path or "").strip()
    if configured:
        return Path(configured)
    return PROJECT_ROOT / "var" / "approvals.db"


def _resolve_audit_db_path(
    args_db: str | None,
    settings: Settings,
) -> Path:
    """按优先级决定审计库路径：命令行 > .env > 项目根 var/audit.db。

    功能点：决策审计与执行审计同库分表（SQLite 开发用；
    生产建议 PostgreSQL，理由见 audit/store.py 模块注释）。
    """
    if args_db:
        return Path(args_db)
    configured = (settings.audit_db_path or "").strip()
    if configured:
        return Path(configured)
    return PROJECT_ROOT / "var" / "audit.db"


def _derive_decision_spool_path(spool_path: Path | None) -> Path | None:
    """从执行审计 spool 路径派生决策审计 spool 路径（功能点：双审计各自补偿）。

    Args:
        spool_path: 执行审计补偿队列路径；None 时返回 None。

    Returns:
        决策审计补偿队列路径（如 audit.spool.jsonl -> audit.spool.decision.jsonl）。
    """
    if spool_path is None:
        return None
    return spool_path.with_name(f"{spool_path.stem}.decision{spool_path.suffix}")


def _export_trace_dump(trace_sink: TraceSink, path: Path) -> None:
    """把内存 trace span 导出为 JSON 文件（功能点：会话后离线排障）。

    Args:
        trace_sink: trace 落点；仅 InMemoryTraceSink 可导出。
        path: 导出文件路径。
    """
    if not isinstance(trace_sink, InMemoryTraceSink):
        _notice("--trace-dump 需要内存 trace 落点（请开启 TRACE_ENABLED），已跳过导出")
        return
    spans = [asdict(span) for span in trace_sink.spans()]
    payload = {"span_count": len(spans), "spans": spans}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
    except OSError as exc:  # pragma: no cover - 取决于文件系统
        _notice(f"trace 导出失败: {exc}")
        return
    _notice(f"已导出 {len(spans)} 条 trace span 到 {path}")


def _build_governance(
    settings: Settings,
    audit_store: AuditStore | None,
    *,
    spool_path: Path | None = None,
) -> tuple[TraceSink, DecisionAuditor, ExecutionAuditor, ResultGovernor]:
    """装配观测 / 双审计 / 结果治理组件（功能点：v2 治理链路集中接线）。

    装配规则：
    - trace：TRACE_ENABLED 时用内存落点，否则 NoopTraceSink（默认关）；
    - 原文暂存：TRACE_RAW_PAYLOAD_ENABLED 时开启带 TTL 的内存原文库；
    - 决策审计：audit_store 非空时落库（同库分表），否则只打 trace 不落库；
      低风险降级记录进独立 spool 补偿队列；
    - 执行审计：只读生命周期落库，写失败进 spool 补偿（本地 JSONL）；
    - 结果治理：全局默认体积/超限/脱敏来自 Settings，
      决策审计、执行审计、治理关卡与 AgentLoop 共用同一 trace_sink。

    Args:
        settings: 全局配置。
        audit_store: 审计存储；None 表示不落库（AUDIT_ENABLED=false）。
        spool_path: 执行审计补偿队列的 JSONL 路径；None 时仅内存暂存。

    Returns:
        (trace_sink, decision_auditor, execution_auditor, governor)。

    Raises:
        ValueError: 结果治理默认配置非法（如体积上限过小/超限策略非法）。
    """
    trace_sink: TraceSink = (
        InMemoryTraceSink() if settings.trace_enabled else NoopTraceSink()
    )
    raw_store: RawPayloadStore | None = (
        InMemoryRawPayloadStore(ttl_s=settings.trace_raw_payload_ttl_s)
        if settings.trace_raw_payload_enabled
        else None
    )
    if audit_store is not None:
        decision_auditor = DecisionAuditor(
            StoreDecisionAuditSink(audit_store),
            trace_sink,
            low_risk_degrade=settings.audit_low_risk_degrade,
            spool=AuditSpool(_derive_decision_spool_path(spool_path)),
        )
        execution_auditor = ExecutionAuditor(
            StoreExecutionAuditSink(audit_store),
            trace_sink,
            raw_store,
            spool=AuditSpool(spool_path),
        )
    else:
        decision_auditor = DecisionAuditor(
            None,
            trace_sink,
            low_risk_degrade=settings.audit_low_risk_degrade,
        )
        execution_auditor = ExecutionAuditor(None, trace_sink, raw_store)
    governor = ResultGovernor(
        default_max_result_chars=settings.agent_result_max_chars,
        default_overflow=settings.agent_result_overflow,  # type: ignore[arg-type]
        redact_enabled=settings.agent_redact_sensitive,
        decision_auditor=decision_auditor,
        trace_sink=trace_sink,
    )
    return trace_sink, decision_auditor, execution_auditor, governor


def _make_store_gate(
    store: ApprovalStore,
    chain: ToolChain,
    prompting: _PromptState | None = None,
) -> StoreBackedGate:
    """构造本次会话的落库审批 gate（同时用作 approver 与 confirmer）。

    同一对象同时承担两条通道：AgentLoop 一次交互即完成审批 + 确认，
    gate 根据 policy 需要把决定分别落进 approval / confirmation 两条记录。

    Args:
        store: 审批存储。
        chain: 已装配的工具链（提供 trace_id 与上下文快照）。
        prompting: 审批提示状态；为 None 时新建一份。

    Returns:
        落库版交互 gate。
    """
    context = chain.context
    return StoreBackedGate(
        store,
        user_id=context.user_id,
        tenant_id=context.tenant_id,
        trace_id=context.trace_id,
        context_snapshot={
            "user_id": context.user_id,
            "tenant_id": context.tenant_id,
            "permissions": sorted(context.permissions),
            "trace_id": context.trace_id,
        },
        prompter=_make_prompter(prompting if prompting is not None else _PromptState()),
        decided_by="cli:user",
    )


def _print_banner(settings: Settings, model: str, chain: ToolChain) -> None:
    """打印本次会话的工具链概览。"""
    names = chain.tool_names
    shown = list(names[:BANNER_TOOL_LIMIT])
    suffix = " ..." if len(names) > BANNER_TOOL_LIMIT else ""

    print(f"已连接 provider={settings.provider} model={model}")
    print(f"已挂载 {len(names)} 个工具：{', '.join(shown)}{suffix}")
    print(f"已授予权限：{', '.join(sorted(chain.permissions)) or '（无）'}")
    if chain.grants.denied:
        print(
            f"因权限白名单被摘除 {len(chain.grants.denied)} 个工具"
            f"（用 --list-tools 查看完整清单）"
        )
    print("有副作用的操作会先向你确认；输入 exit 退出。")


def _make_sigint_handler(
    abort: Callable[[str], bool],
    is_turn_active: Callable[[], bool],
    is_prompting: Callable[[], bool],
) -> Callable[[int, Any], None]:
    """构造 SIGINT 处理器：运行中中止本轮，空闲时按原语义退出。

    审批提示（input）阻塞期间按 Ctrl+C：先发中止信号，再抛
    KeyboardInterrupt 打断 input()（PEP 475 会自动重试 input，
    不抛异常就退不出来）。

    Args:
        abort: 中止当前轮次的函数（通常传入 ``agent.abort``）。
        is_turn_active: 当前是否有进行中的轮次。
        is_prompting: 当前是否阻塞在审批/确认的 input() 提示上。

    Returns:
        可直接注册给 ``signal.signal(signal.SIGINT, ...)`` 的处理函数。
    """

    def handle_sigint(signum: int, frame: Any) -> None:
        if is_turn_active():
            abort("ctrl+c")
            if is_prompting():
                raise KeyboardInterrupt
            return
        raise KeyboardInterrupt

    return handle_sigint


class _StreamPrinter:
    """事件流打印器：增量文本实时输出，assistant 消息收束时收行。

    通过 ``agent.run(user_input, on_event=printer.on_event)`` 订阅事件：
    - message_update：打印一段增量文本，行首时先补 ``助手> `` 前缀；
    - message_end / message_discarded（仅 assistant）：一轮输出结束，
      行未收则换行，下一轮重新打印前缀。
    """

    __slots__ = ("_line_open", "_wrote_any")

    def __init__(self) -> None:
        self._line_open = False
        self._wrote_any = False

    @property
    def wrote_any(self) -> bool:
        """本轮是否已经打印过增量文本。"""
        return self._wrote_any

    def on_event(self, event: AgentEvent) -> None:
        """事件订阅器：按事件类型驱动打印与收行。"""
        if isinstance(event, MessageUpdate):
            self._write(event.assistant_message_event.content)
        elif (
            isinstance(event, (MessageEnd, MessageDiscarded))
            and event.message.get("role") == "assistant"
        ):
            self._close_line()

    def _write(self, delta: str) -> None:
        """打印一段增量文本；行首时先补上助手前缀。"""
        if not self._line_open:
            print("助手> ", end="", flush=True)
            self._line_open = True
        print(delta, end="", flush=True)
        self._wrote_any = True

    def _close_line(self) -> None:
        """一轮 assistant 输出结束：行未收则换行（已收行时重复调用不出空行）。"""
        if self._line_open:
            print()
            self._line_open = False


async def _repl(agent: AgentLoop, prompting: _PromptState | None = None) -> None:
    """跑交互式对话循环。

    运行中按 Ctrl+C 中止本轮（信号经 abort 传到 handler，立即中断），
    空闲（等待输入）时按 Ctrl+C 退出。
    """
    if prompting is None:
        prompting = _PromptState()
    turn_active = False
    previous_handler: Any = None
    installed = False
    try:
        previous_handler = signal.signal(
            signal.SIGINT,
            _make_sigint_handler(
                agent.abort,
                lambda: turn_active,
                lambda: prompting.active,
            ),
        )
        installed = True
    except (ValueError, OSError):
        # 非主线程等场景无法安装信号处理器：退回默认行为
        pass

    try:
        while True:
            try:
                user_input = input("\n你> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if user_input.lower() in EXIT_WORDS:
                break
            if user_input == RESET_COMMAND:
                agent.reset()
                print("已重置会话。")
                continue
            if not user_input:
                continue

            turn_active = True
            printer = _StreamPrinter()
            try:
                outcome = await agent.run(
                    user_input,
                    on_event=printer.on_event,
                )
            except (EOFError, KeyboardInterrupt):
                print()
                break
            except LLMQuotaExceeded as exc:
                print(f"配额不足: {exc}（输入 {RESET_COMMAND} 可开启新会话）")
                continue
            except LLMError as exc:
                print(f"LLM 调用失败: {exc}")
                continue
            except RuntimeError as exc:
                print(f"运行失败: {exc}")
                continue
            finally:
                turn_active = False

            # 中止 / 护栏叫停 / 失败：本轮没有可展示的最终回复，按状态给出提示
            if outcome.status == "aborted":
                print(
                    f"\n已中止本轮（{outcome.abort_reason or 'user'}），可继续输入。"
                )
                continue
            if outcome.status == "stopped":
                # 护栏叫停（如 MAX_TURNS_EXCEEDED）：打印护栏给出的说明
                print(outcome.message or "本轮已被护栏停止。")
                continue
            if outcome.status == "failed":
                print(outcome.message or "本轮执行失败。")
                continue
            if not printer.wrote_any:
                # 模型没产出任何增量文本（如空回复兜底文案）：回退为一次性打印
                print(f"助手> {outcome.text}")
    finally:
        if installed:
            signal.signal(signal.SIGINT, previous_handler)


async def _agent_session(
    settings: Settings,
    options: ToolchainOptions,
    mcp_config_path: str,
    approval_store: ApprovalStore,
    audit_store: AuditStore | None = None,
    audit_spool_path: Path | None = None,
    trace_dump_path: Path | None = None,
) -> None:
    """Agent 模式：挂载工具链并进入交互对话。

    功能点（v2 治理链路接线）：本函数把同一套观测/审计/治理组件
    同时接到 ToolchainOptions（运行时闸门/执行）与 AgentLoopOptions
    （模型调用/结果治理/上下文写回/终止判定），共享同一 trace_id；
    会话退出时 flush 双审计 spool，并在指定 trace_dump_path 时导出 trace。
    """
    _, _, model = settings.resolve_llm()

    specs = _load_specs_or_degrade(options, mcp_config_path)
    if specs is None:
        return

    # 观测 + 决策/执行双审计 + 结果治理关卡：同一 trace_sink 串起同一条追踪链
    trace_sink, decision_auditor, execution_auditor, governor = _build_governance(
        settings, audit_store, spool_path=audit_spool_path
    )

    # 全项目只经由 llm/ 层访问模型，不在这里直接碰厂商 SDK
    quota = build_quota(settings)
    llm = create_llm(settings, quota=quota)
    try:
        async with toolchain_session(
            specs,
            replace(
                options,
                approval_store=approval_store,
                decision_auditor=decision_auditor,
                execution_auditor=execution_auditor,
                trace_sink=trace_sink,
            ),
        ) as chain:
            if not chain.tool_names:
                print("没有可用的工具，请检查 MCP 配置与权限白名单。")
                return

            # 审批与确认走同一个落库 gate：一次交互同时满足两条通道
            prompt_state = _PromptState()
            gate = _make_store_gate(approval_store, chain, prompt_state)
            # 护栏：无进展护栏（ProgressGuard）先判死循环（连续无进展 → NO_PROGRESS），
            # 轮次上限（MaxRoundsGuard）兜底；finalize 走严格模式映射
            guard = LoopGuard(
                [
                    ProgressGuard(
                        stagnation_window=settings.agent_stagnation_window
                    ),
                    MaxRoundsGuard(),
                ]
            )
            agent = AgentLoop(
                llm,
                chain.snapshot,
                chain.runtime,
                chain.context,
                options=AgentLoopOptions(
                    system_prompt=DEFAULT_SYSTEM_PROMPT,
                    model=model,
                    approver=gate,
                    confirmer=gate,
                    snapshot_provider=chain.refresh,
                    quota=quota,
                    call_retry_budget=settings.agent_call_retry_budget,
                    finish_turn=guard.after_turn,
                    finalize=guard.finalize,
                    # 功能点：v2 治理链路装配（结果治理 / 决策审计 / trace / 上下文预算）
                    governor=governor,
                    decision_auditor=decision_auditor,
                    trace_sink=trace_sink,
                    context_budget_chars=(
                        settings.agent_context_budget_chars
                        if settings.agent_context_budget_chars > 0
                        else None
                    ),
                ),
            )
            _print_banner(settings, model, chain)
            await _repl(agent, prompt_state)
    finally:
        # 功能点：退出前 flush 双审计补偿队列（在 audit_store 关闭前补写）
        decision_auditor.flush()
        execution_auditor.flush()
        if trace_dump_path is not None:
            _export_trace_dump(trace_sink, trace_dump_path)
        await llm.aclose()

    print("bye")


async def _list_tools(
    options: ToolchainOptions,
    mcp_config_path: str,
) -> None:
    """连上工具链并打印挂载的工具清单。"""
    specs = _load_specs_or_degrade(options, mcp_config_path)
    if specs is None:
        return

    async with toolchain_session(specs, options) as chain:
        # 反映 .env 里的最新禁用名单
        chain.refresh()
        disabled = [spec.name for spec in specs if not spec.enabled]
        if disabled:
            print(f"已禁用的 MCP Server（不连接、不注册）：{', '.join(disabled)}")
        print(f"共挂载 {len(chain.tool_names)} 个工具：")
        for name in chain.tool_names:
            tool = chain.snapshot.tools[name]
            policy = tool.policy
            flags: list[str] = []
            if policy.needs_approval:
                flags.append("需审批")
            if policy.needs_confirmation:
                flags.append("需确认")
            if policy.retry_eligible:
                flags.append(f"可重试x{policy.max_retries}")
            suffix = f" [{', '.join(flags)}]" if flags else ""
            print(
                f"  - {name}  permission={policy.permission} "
                f"risk={policy.risk} effect={policy.effect} "
                f"source={tool.source}{suffix}"
            )
        if chain.grants.denied:
            print(f"\n因权限白名单被摘除 {len(chain.grants.denied)} 个工具：")
            for name in chain.grants.denied_names:
                print(f"  - {name}")


def _resolve_modes(args: argparse.Namespace) -> tuple[bool, bool]:
    """按命令行参数算出 (是否挂本地工具, 是否连 MCP)。"""
    if args.chat_only:
        return False, False
    if args.local_only:
        return True, False
    if args.mcp_only:
        return False, True
    return True, True


def _build_toolchain_options(
    args: argparse.Namespace,
    settings: Settings,
    *,
    include_local: bool,
    include_mcp: bool,
) -> ToolchainOptions:
    """把命令行参数与配置装配成一次会话的工具链选项。"""
    return ToolchainOptions(
        include_local=include_local,
        include_mcp=include_mcp,
        include_shell=bool(args.enable_shell),
        include_fs_tools=bool(args.enable_fs_tools),
        allowlist=merge_allowlists(args.allow_permission, settings.agent_permissions),
        disabled_servers=parse_disabled_servers(settings.mcp_disabled_servers),
        user_id=args.user_id or settings.agent_user_id,
        tenant_id=args.tenant_id or settings.agent_tenant_id,
        degrade_on_mcp_failure=include_local,
        on_notice=_notice,
        env_path=active_env_file(),
    )


def main(argv: list[str] | None = None) -> None:
    """order-agent 命令行入口。"""
    _guard_console_encoding()
    args = _build_parser().parse_args(argv)

    try:
        settings = _apply_overrides(get_settings(), args.provider, args.model)
    except ValueError as exc:
        print(f"配置错误: {exc}")
        return
    if args.trace_dump and not settings.trace_enabled:
        # 功能点：指定 --trace-dump 时自动开启 trace，否则无法采集 span
        settings = settings.model_copy(update={"trace_enabled": True})

    if args.check:
        _check(settings)
        if args.ping:
            asyncio.run(_ping(settings))
        return

    include_local, include_mcp = _resolve_modes(args)
    toolchain_options = _build_toolchain_options(
        args,
        settings,
        include_local=include_local,
        include_mcp=include_mcp,
    )

    if args.list_tools:
        try:
            asyncio.run(_list_tools(toolchain_options, args.mcp_config))
        except (ConfigurationError, ValueError) as exc:
            print(f"配置错误: {exc}")
        except Exception as exc:  # noqa: BLE001 - 顶层入口，不给用户看堆栈
            print(f"运行失败: {exc}")
        return

    if not include_local and not include_mcp:
        # --chat-only：纯对话，走异步 provider
        try:
            asyncio.run(_chat(settings))
        except (ConfigurationError, ValueError, NotImplementedError) as exc:
            print(f"配置错误: {exc}")
        return

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    # httpx 的 INFO 日志会把每次请求都打出来，对交互式对话太吵
    for noisy in ("httpx", "httpx2", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    try:
        store = SqliteApprovalStore(
            _resolve_approval_db_path(args.approval_db, settings)
        )
    except Exception as exc:  # noqa: BLE001 - 顶层入口，不给用户看堆栈
        print(f"运行失败: {exc}")
        return

    # 审计存储（功能点：决策/执行双审计同库分表；AUDIT_ENABLED=false 时不落库）
    audit_store: AuditStore | None = None
    audit_spool_path: Path | None = None
    if settings.audit_enabled:
        try:
            audit_db_path = _resolve_audit_db_path(args.audit_db, settings)
            audit_store = SqliteAuditStore(audit_db_path)
            # 补偿队列落盘路径：仅文件库需要（:memory: 时仅在内存暂存）
            if str(audit_db_path) != ":memory:":
                audit_spool_path = audit_db_path.with_suffix(".spool.jsonl")
        except Exception as exc:  # noqa: BLE001 - 顶层入口，不给用户看堆栈
            print(f"运行失败: {exc}")
            store.close()
            return

    trace_dump_path = Path(args.trace_dump) if args.trace_dump else None
    try:
        asyncio.run(
            _agent_session(
                settings,
                toolchain_options,
                args.mcp_config,
                store,
                audit_store,
                audit_spool_path,
                trace_dump_path,
            )
        )
    except (ConfigurationError, ValueError, NotImplementedError) as exc:
        print(f"配置错误: {exc}")
    except Exception as exc:  # noqa: BLE001 - 顶层入口，不给用户看堆栈
        print(f"运行失败: {exc}")
    finally:
        store.close()
        if audit_store is not None:
            audit_store.close()


if __name__ == "__main__":
    main()