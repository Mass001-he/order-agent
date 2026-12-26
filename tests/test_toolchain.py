"""工具链装配与权限策略的测试（mock MCP，不联网）。"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from mcp.types import Tool

from order_agent.mcp.config import ServerSpec
from order_agent.mcp.setup import DiscoveredServer
from order_agent.permissions import (
    merge_allowlists,
    parse_allowlist,
    resolve_grants,
)
from order_agent.toolchain import ToolchainOptions, build_toolchain, toolchain_session
from order_agent.tools.local import LOCAL_DEPENDENCY

# ---------------------------------------------------------------- 假数据


class FakeClient:
    """假的 MCP 客户端。"""

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        """记录调用并返回空结果。"""
        return None


def make_spec(
    name: str = "mcd-mcp",
    prefix: str = "mcd",
    api: str = "mcd",
) -> ServerSpec:
    """构造一个测试用的 ServerSpec。"""
    return ServerSpec(
        name=name,
        url="https://example.test/mcp",
        headers={},
        prefix=prefix,
        api=api,
        dependency=f"{name}-dep",
        max_chars=8000,
    )


def make_remote_tool(name: str) -> Tool:
    """构造一个远端工具描述。"""
    return Tool(
        name=name,
        description=f"远端工具 {name}",
        input_schema={"type": "object", "properties": {}},
    )


def make_discovered(*tool_names: str) -> list[DiscoveredServer]:
    """构造一组已连接的远端 Server。"""
    return [
        DiscoveredServer(
            spec=make_spec(),
            client=FakeClient(),
            tools=tuple(make_remote_tool(name) for name in tool_names),
        )
    ]


# ---------------------------------------------------------------- 工具链


def test_local_only_chain_mounts_local_tools() -> None:
    """只挂本地工具时，工具链里是两个画像工具 + 转账工具 + 完成宣告工具。"""
    chain = build_toolchain(options=ToolchainOptions(include_local=True))

    assert set(chain.tool_names) == {
        "local_get_user_location",
        "local_get_drink_preference",
        "local_transfer",
        "finish_task",
    }
    assert chain.permissions == frozenset(
        {"profile:read", "transfer:execute", "task:finish"}
    )
    assert LOCAL_DEPENDENCY in chain.healthy_dependencies


def test_local_and_mcp_tools_are_merged() -> None:
    """本地工具与 MCP 工具合并进同一条工具链。"""
    chain = build_toolchain(
        make_discovered("query-meals", "create-order"),
        options=ToolchainOptions(include_local=True),
    )

    names = set(chain.tool_names)
    assert "local_get_user_location" in names
    assert "mcd_query_meals" in names
    assert "mcd_create_order" in names
    # 权限按已挂载工具的声明汇总
    assert chain.permissions == frozenset(
        {
            "profile:read",
            "transfer:execute",
            "task:finish",
            "mcd:read",
            "mcd:order",
        }
    )


def test_mcp_only_chain_has_no_local_tools() -> None:
    """只连 MCP 时不挂本地工具。"""
    chain = build_toolchain(
        make_discovered("query-meals"),
        options=ToolchainOptions(include_local=False),
    )

    assert set(chain.tool_names) == {"mcd_query_meals"}
    assert "profile:read" not in chain.permissions


def test_denied_tools_are_dropped_from_snapshot() -> None:
    """被策略拉黑的工具不进快照，也不授予权限。"""
    chain = build_toolchain(
        make_discovered("query-meals", "create-order"),
        options=ToolchainOptions(
            include_local=True,
            denied_tools=frozenset({"create-order"}),
        ),
    )

    assert "mcd_create_order" not in chain.tool_names
    assert "mcd_query_meals" in chain.tool_names
    assert "mcd:order" not in chain.permissions


def test_denied_local_tools_are_dropped() -> None:
    """本地工具也能按名字拉黑。"""
    chain = build_toolchain(
        options=ToolchainOptions(
            include_local=True,
            denied_tools=frozenset({"local_get_drink_preference"}),
        ),
    )

    assert "local_get_drink_preference" not in chain.tool_names
    assert "local_get_user_location" in chain.tool_names


def test_allowlist_removes_tools_from_snapshot() -> None:
    """白名单外的工具不进快照，模型也看不见它们。"""
    chain = build_toolchain(
        make_discovered("query-meals", "create-order"),
        options=ToolchainOptions(
            include_local=True,
            allowlist=frozenset({"profile:read", "mcd:read"}),
        ),
    )

    assert "mcd_query_meals" in chain.tool_names
    assert "mcd_create_order" not in chain.tool_names
    assert "local_get_user_location" in chain.tool_names
    assert chain.permissions == frozenset({"profile:read", "mcd:read"})
    assert chain.grants.denied_names == (
        "mcd_create_order",
        "local_transfer",
        "finish_task",
    )


def test_context_carries_user_and_permissions() -> None:
    """执行上下文里带上会话身份与已授予权限。"""
    chain = build_toolchain(
        options=ToolchainOptions(include_local=True, user_id="cust-2002"),
    )

    assert chain.context.user_id == "cust-2002"
    assert chain.context.tenant_id == "demo-tenant"
    assert "profile:read" in chain.context.permissions


# ---------------------------------------------------------------- 会话


def test_session_keeps_mcp_connection_alive() -> None:
    """会话期间 MCP 连接保持可用。"""
    specs = (make_spec(),)

    async def connector(stack: Any, spec: ServerSpec) -> DiscoveredServer:
        return DiscoveredServer(
            spec=spec,
            client=FakeClient(),
            tools=(make_remote_tool("query-meals"),),
        )

    async def run() -> tuple[str, ...]:
        async with toolchain_session(
            specs,
            ToolchainOptions(include_local=False, connector=connector),
        ) as chain:
            return chain.tool_names

    assert asyncio.run(run()) == ("mcd_query_meals",)


def test_session_degrades_to_local_when_mcp_fails() -> None:
    """MCP 全挂且允许降级时，本地工具照常挂载。"""
    specs = (make_spec(),)
    notices: list[str] = []

    async def connector(stack: Any, spec: ServerSpec) -> DiscoveredServer:
        raise ConnectionError("连不上")

    async def run() -> tuple[str, ...]:
        async with toolchain_session(
            specs,
            ToolchainOptions(
                connector=connector,
                degrade_on_mcp_failure=True,
                on_notice=notices.append,
            ),
        ) as chain:
            return chain.tool_names

    assert "local_get_user_location" in asyncio.run(run())
    assert notices and "MCP 连接失败" in notices[0]


def test_session_raises_when_mcp_fails_without_degrade() -> None:
    """MCP 全挂且不允许降级时直接报错。"""
    specs = (make_spec(),)

    async def connector(stack: Any, spec: ServerSpec) -> DiscoveredServer:
        raise ConnectionError("连不上")

    async def run() -> None:
        async with toolchain_session(
            specs,
            ToolchainOptions(
                connector=connector,
                degrade_on_mcp_failure=False,
            ),
        ):
            pass

    with pytest.raises(RuntimeError, match="没有可用的 MCP Server"):
        asyncio.run(run())


# ---------------------------------------------------------------- 权限策略


def test_parse_allowlist_handles_blank_values() -> None:
    """空白与空串都表示"不限制"。"""
    assert parse_allowlist(None) is None
    assert parse_allowlist("") is None
    assert parse_allowlist(" , ") is None
    assert parse_allowlist("mcd:read, coffee:read") == frozenset(
        {"mcd:read", "coffee:read"}
    )


def test_merge_allowlists_prefers_cli() -> None:
    """命令行给了白名单就不再看环境变量。"""
    assert merge_allowlists(["mcd:read"], "coffee:read") == frozenset({"mcd:read"})
    assert merge_allowlists(None, "coffee:read") == frozenset({"coffee:read"})
    assert merge_allowlists(None, None) is None


def test_resolve_grants_without_allowlist_grants_everything() -> None:
    """没有白名单时，按工具声明全量授予权限。"""
    chain = build_toolchain(
        make_discovered("query-meals"),
        options=ToolchainOptions(include_local=True),
    )

    grants = resolve_grants([], None)
    assert grants.permissions == frozenset()
    assert grants.denied == ()

    assert chain.grants.permissions == frozenset(
        {"profile:read", "transfer:execute", "task:finish", "mcd:read"}
    )