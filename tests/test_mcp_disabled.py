"""MCP Server 禁用开关的测试。

覆盖两层开关：
- mcp.json 里的 ``enabled`` 字段（Server 级开关，写在配置里）；
- 环境变量 ``MCP_DISABLED_SERVERS``（额外禁用名单，只能禁不能启）。

生效时机是"连接前 + 注册时"双保险：被禁用的 Server 既不会被连接，
它的工具也不会进注册表。
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from mcp.types import Tool

from order_agent.mcp.config import (
    ServerSpec,
    apply_disabled_servers,
    load_server_specs,
    parse_disabled_servers,
)
from order_agent.mcp.connection import connect_servers
from order_agent.mcp.setup import DiscoveredServer, build_registry
from order_agent.toolchain import build_toolchain


def make_spec(name: str = "mcd-mcp", *, enabled: bool = True) -> ServerSpec:
    """构造一个测试用的 ServerSpec。"""
    return ServerSpec(
        name=name,
        url="https://example.test/mcp",
        headers={},
        prefix="mcd",
        api="mcd",
        dependency=f"{name}-dep",
        max_chars=8000,
        enabled=enabled,
    )


class FakeClient:
    """假的 MCP 客户端，仅用于满足装配时的类型要求。"""

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        """本用例不会真的调用远端工具。"""
        raise NotImplementedError


def make_remote_tool(name: str) -> Tool:
    """构造一个远端工具描述。"""
    return Tool(
        name=name,
        description="远端工具",
        input_schema={"type": "object", "properties": {}},
    )


def write_config(tmp_path: Path, servers: dict[str, Any]) -> Path:
    """把 mcpServers 配置写到临时文件。"""
    path = tmp_path / "mcp.json"
    path.write_text(json.dumps({"mcpServers": servers}), encoding="utf-8")
    return path


# ---------------------------------------------------------------- 配置解析


def test_enabled_defaults_to_true(tmp_path: Path) -> None:
    """没写 enabled 时默认启用。"""
    path = write_config(
        tmp_path,
        {"my-coffee": {"type": "streamable-http", "url": "https://luckin.test/mcp"}},
    )

    spec = load_server_specs(path)[0]

    assert spec.enabled is True


def test_enabled_false_disables_server(tmp_path: Path) -> None:
    """mcp.json 里写 enabled: false 即禁用该 Server。"""
    path = write_config(
        tmp_path,
        {
            "my-coffee": {
                "type": "streamable-http",
                "url": "https://luckin.test/mcp",
            },
            "mcd-mcp": {
                "type": "streamable-http",
                "url": "https://mcd.test/mcp",
                "enabled": False,
            },
        },
    )

    specs = load_server_specs(path)

    assert [spec.enabled for spec in specs] == [True, False]


@pytest.mark.parametrize("raw", ["false", "False", "0", "no", "off"])
def test_enabled_accepts_false_like_strings(tmp_path: Path, raw: str) -> None:
    """字符串写法也要能禁用——bool("false") 是 True，直接 bool() 会让禁用失效。"""
    path = write_config(
        tmp_path,
        {
            "mcd-mcp": {
                "type": "streamable-http",
                "url": "https://mcd.test/mcp",
                "enabled": raw,
            }
        },
    )

    spec = load_server_specs(path)[0]

    assert spec.enabled is False


@pytest.mark.parametrize("raw", ["true", "True", "1", "yes", "on"])
def test_enabled_accepts_true_like_strings(tmp_path: Path, raw: str) -> None:
    """字符串写法也能显式启用。"""
    path = write_config(
        tmp_path,
        {
            "mcd-mcp": {
                "type": "streamable-http",
                "url": "https://mcd.test/mcp",
                "enabled": raw,
            }
        },
    )

    spec = load_server_specs(path)[0]

    assert spec.enabled is True


def test_invalid_enabled_raises_runtime_error(tmp_path: Path) -> None:
    """看不懂的 enabled 取值直接报错，不做静默兜底。"""
    path = write_config(
        tmp_path,
        {
            "mcd-mcp": {
                "type": "streamable-http",
                "url": "https://mcd.test/mcp",
                "enabled": "maybe",
            }
        },
    )

    with pytest.raises(RuntimeError, match="enabled"):
        load_server_specs(path)


# ---------------------------------------------------------------- 禁用名单


def test_parse_disabled_servers_returns_empty_for_none() -> None:
    """没配置禁用名单时不禁用任何 Server。"""
    assert parse_disabled_servers(None) == frozenset()
    assert parse_disabled_servers("") == frozenset()
    assert parse_disabled_servers("  ,  ") == frozenset()


def test_parse_disabled_servers_splits_and_lowercases() -> None:
    """逗号分隔，大小写不敏感。"""
    assert parse_disabled_servers("MCD-MCP, my-coffee ,,mcd-mcp") == frozenset(
        {"mcd-mcp", "my-coffee"}
    )


def test_apply_disabled_servers_marks_matching_specs() -> None:
    """名单里的 Server 被标记为禁用，其余保持原样。"""
    specs = (make_spec("my-coffee"), make_spec("mcd-mcp"))

    result = apply_disabled_servers(specs, frozenset({"mcd-mcp"}))

    assert [spec.enabled for spec in result] == [True, False]


def test_apply_disabled_servers_cannot_enable_disabled_server() -> None:
    """环境变量只能额外禁用，不能反过来启用配置文件里已禁用的 Server。"""
    specs = (make_spec("mcd-mcp", enabled=False),)

    result = apply_disabled_servers(specs, frozenset({"my-coffee"}))

    assert result[0].enabled is False


def test_apply_disabled_servers_keeps_original_when_list_empty() -> None:
    """名单为空时原样返回。"""
    specs = (make_spec("my-coffee"),)

    assert apply_disabled_servers(specs, frozenset()) == specs


# ---------------------------------------------------------------- 注册层


def test_build_registry_skips_disabled_server() -> None:
    """被禁用的 Server 的工具不进注册表。"""
    discovered = [
        DiscoveredServer(
            spec=make_spec("my-coffee"),
            client=FakeClient(),
            tools=(make_remote_tool("queryShopList"),),
        ),
        DiscoveredServer(
            spec=make_spec("mcd-mcp", enabled=False),
            client=FakeClient(),
            tools=(make_remote_tool("query-meals"),),
        ),
    ]

    registry, routes, _ = build_registry(discovered)

    assert set(routes) == {"mcd_queryShopList"}
    assert "mcd_query_meals" not in routes
    with pytest.raises(KeyError):
        registry.get("mcd_query_meals", "1.0.0")


def test_build_registry_excludes_disabled_dependency() -> None:
    """被禁用的 Server 的依赖不算健康依赖。"""
    discovered = [
        DiscoveredServer(
            spec=make_spec("mcd-mcp", enabled=False),
            client=FakeClient(),
            tools=(make_remote_tool("query-meals"),),
        ),
    ]

    _, _, healthy = build_registry(discovered)

    assert healthy == {"local-profile-store"}


# ---------------------------------------------------------------- 连接层


async def _collect(specs: list[ServerSpec], connector: Any) -> list[str]:
    """跑一遍连接流程，返回连上的 Server 名。"""
    async with connect_servers(specs, connector=connector) as discovered:
        return [server.spec.name for server in discovered]


def test_connect_servers_skips_disabled_server() -> None:
    """被禁用的 Server 根本不会被连接。"""
    specs = [make_spec("my-coffee"), make_spec("mcd-mcp", enabled=False)]
    connected: list[str] = []

    async def connector(stack: Any, spec: ServerSpec) -> DiscoveredServer:
        connected.append(spec.name)
        return DiscoveredServer(spec=spec, client=FakeClient(), tools=())

    assert asyncio.run(_collect(specs, connector)) == ["my-coffee"]
    assert connected == ["my-coffee"]


def test_connect_servers_returns_empty_when_all_disabled() -> None:
    """全部禁用是主动选择，不该报"没有可用的 MCP Server"。"""

    async def connector(stack: Any, spec: ServerSpec) -> DiscoveredServer:
        raise AssertionError("被禁用的 Server 不该进入连接流程")

    specs = [make_spec("my-coffee", enabled=False), make_spec("mcd-mcp", enabled=False)]

    assert asyncio.run(_collect(specs, connector)) == []


def test_connect_servers_still_raises_when_enabled_server_fails() -> None:
    """启用中的 Server 连不上时，原有的报错语义不变。"""
    specs = [make_spec("my-coffee")]

    async def connector(stack: Any, spec: ServerSpec) -> DiscoveredServer:
        raise ConnectionError("连不上")

    with pytest.raises(RuntimeError, match="没有可用的 MCP Server"):
        asyncio.run(_collect(specs, connector))


# ---------------------------------------------------------------- 工具链


def test_toolchain_has_no_tools_from_disabled_server() -> None:
    """装配出的工具链里不应出现被禁用 Server 的工具。"""
    discovered = [
        DiscoveredServer(
            spec=make_spec("my-coffee"),
            client=FakeClient(),
            tools=(make_remote_tool("queryShopList"),),
        ),
        DiscoveredServer(
            spec=make_spec("mcd-mcp", enabled=False),
            client=FakeClient(),
            tools=(make_remote_tool("query-meals"),),
        ),
    ]

    chain = build_toolchain(discovered)

    assert "mcd_query_meals" not in chain.tool_names
    assert "mcd_queryShopList" in chain.tool_names
