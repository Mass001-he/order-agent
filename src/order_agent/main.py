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
- --mcp-config：MCP 配置文件路径
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from typing import Any

from .agent.loop import AgentLoop
from .agent.prompts import SYSTEM_PROMPT
from .config import (
    SUPPORTED_PROVIDERS,
    ConfigurationError,
    Settings,
    active_env_file,
    get_settings,
)
from .llm import (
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
from .runtime.registry import ToolDefinition
from .toolchain import ToolChain, toolchain_session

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
        "--mcp-config",
        metavar="PATH",
        dest="mcp_config",
        default=str(DEFAULT_CONFIG_PATH),
        help=f"MCP 配置文件路径（默认 {DEFAULT_CONFIG_PATH}）",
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
            try:
                resp = await llm.complete(messages)
            except LLMQuotaExceeded as exc:
                print(f"配额不足: {exc}（输入 {RESET_COMMAND} 可开启新会话）")
                continue
            except LLMError as exc:
                print(f"LLM 调用失败: {exc}")
                continue

            print(f"助手> {resp.content or ''}")
            history.append({"role": "user", "content": user_input})
            history.append({"role": "assistant", "content": resp.content or ""})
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


def _make_gate(label: str):
    """构造交互式放行器。

    Args:
        label: 提示语里的标签，比如"高风险操作"或"不可逆操作"。

    Returns:
        (调用, 工具) -> 是否放行 的可调用对象。
    """

    def gate(call: ToolCall, tool: ToolDefinition) -> bool:
        print(f"\n[{label}] {tool.name}（{tool.description or '无描述'}）")
        print(f"参数：{json.dumps(call.arguments, ensure_ascii=False, default=str)}")
        try:
            answer = input("确认执行？(y/N) ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return False
        return answer in ("y", "yes")

    return gate


def _make_approver():
    """构造交互式的审批凭证签发器。"""
    return _make_gate("高风险操作")


def _make_confirmer():
    """构造交互式的用户确认器（不可逆操作）。"""
    return _make_gate("不可逆操作")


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


async def _repl(agent: AgentLoop) -> None:
    """跑交互式对话循环。"""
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

        try:
            answer = await agent.run(user_input)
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

        print(f"助手> {answer}")


async def _agent_session(
    settings: Settings,
    *,
    include_local: bool,
    include_mcp: bool,
    allowlist: frozenset[str] | None,
    disabled_servers: frozenset[str],
    user_id: str,
    mcp_config_path: str,
) -> None:
    """Agent 模式：挂载工具链并进入交互对话。"""
    _, _, model = settings.resolve_llm()

    specs: tuple[ServerSpec, ...] = ()
    if include_mcp:
        try:
            specs = _load_specs(mcp_config_path, disabled_servers)
        except ConfigurationError as exc:
            if not include_local:
                print(f"配置错误: {exc}")
                return
            _notice(f"{exc}（本次降级为只用本地工具）")

    # 全项目只经由 llm/ 层访问模型，不在这里直接碰厂商 SDK
    quota = build_quota(settings)
    llm = create_llm(settings, quota=quota)
    try:
        async with toolchain_session(
            specs,
            include_local=include_local,
            include_mcp=include_mcp,
            allowlist=allowlist,
            disabled_servers=disabled_servers,
            user_id=user_id,
            degrade_on_mcp_failure=include_local,
            on_notice=_notice,
            env_path=active_env_file(),
        ) as chain:
            if not chain.tool_names:
                print("没有可用的工具，请检查 MCP 配置与权限白名单。")
                return

            agent = AgentLoop(
                llm,
                chain.snapshot,
                chain.runtime,
                chain.context,
                model=model,
                approver=_make_approver(),
                confirmer=_make_confirmer(),
                snapshot_provider=chain.refresh,
                quota=quota,
                call_retry_budget=settings.agent_call_retry_budget,
            )
            _print_banner(settings, model, chain)
            await _repl(agent)
    finally:
        await llm.aclose()

    print("bye")


async def _list_tools(
    *,
    include_local: bool,
    include_mcp: bool,
    allowlist: frozenset[str] | None,
    disabled_servers: frozenset[str],
    user_id: str,
    mcp_config_path: str,
) -> None:
    """连上工具链并打印挂载的工具清单。"""
    specs: tuple[ServerSpec, ...] = ()
    if include_mcp:
        try:
            specs = _load_specs(mcp_config_path, disabled_servers)
        except ConfigurationError as exc:
            if not include_local:
                print(f"配置错误: {exc}")
                return
            _notice(f"{exc}（本次降级为只用本地工具）")

    async with toolchain_session(
        specs,
        include_local=include_local,
        include_mcp=include_mcp,
        allowlist=allowlist,
        disabled_servers=disabled_servers,
        user_id=user_id,
        degrade_on_mcp_failure=include_local,
        on_notice=_notice,
        env_path=active_env_file(),
    ) as chain:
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


def main(argv: list[str] | None = None) -> None:
    """order-agent 命令行入口。"""
    _guard_console_encoding()
    args = _build_parser().parse_args(argv)

    try:
        settings = _apply_overrides(get_settings(), args.provider, args.model)
    except ValueError as exc:
        print(f"配置错误: {exc}")
        return

    if args.check:
        _check(settings)
        if args.ping:
            asyncio.run(_ping(settings))
        return

    include_local, include_mcp = _resolve_modes(args)
    allowlist = merge_allowlists(args.allow_permission, settings.agent_permissions)
    disabled_servers = parse_disabled_servers(settings.mcp_disabled_servers)
    user_id = args.user_id or settings.agent_user_id

    if args.list_tools:
        try:
            asyncio.run(
                _list_tools(
                    include_local=include_local,
                    include_mcp=include_mcp,
                    allowlist=allowlist,
                    disabled_servers=disabled_servers,
                    user_id=user_id,
                    mcp_config_path=args.mcp_config,
                )
            )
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
        asyncio.run(
            _agent_session(
                settings,
                include_local=include_local,
                include_mcp=include_mcp,
                allowlist=allowlist,
                disabled_servers=disabled_servers,
                user_id=user_id,
                mcp_config_path=args.mcp_config,
            )
        )
    except (ConfigurationError, ValueError, NotImplementedError) as exc:
        print(f"配置错误: {exc}")
    except Exception as exc:  # noqa: BLE001 - 顶层入口，不给用户看堆栈
        print(f"运行失败: {exc}")


if __name__ == "__main__":
    main()