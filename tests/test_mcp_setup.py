"""MCP 工具装配与连接逻辑的测试。"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from mcp.types import CallToolResult, TextContent, Tool
from pydantic import ValidationError

from order_agent.mcp.config import ServerSpec
from order_agent.mcp.connection import connect_servers
from order_agent.mcp.setup import (
    DiscoveredServer,
    JsonSchemaInput,
    build_registry,
    make_mcp_handler,
)
from order_agent.runtime.contracts import ExecutionContext, ToolBusinessError

CONTEXT = ExecutionContext(
    user_id="cust-1001",
    tenant_id="demo-tenant",
    permissions=frozenset({"mcd:read"}),
)


class FakeClient:
    """假的 MCP 客户端，记录调用并返回预置结果。"""

    def __init__(self, result: Any = None, error: Exception | None = None) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._result = result
        self._error = error

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        """记录调用并返回结果（或抛出预置异常）。"""
        self.calls.append((name, dict(arguments or {})))
        if self._error is not None:
            raise self._error
        return self._result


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


def make_remote_tool(name: str, description: str = "远端工具") -> Tool:
    """构造一个远端工具描述。"""
    return Tool(
        name=name,
        description=description,
        input_schema={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    )


# ---------------------------------------------------------------- 装配


def test_build_registry_prefixes_tool_names() -> None:
    discovered = [
        DiscoveredServer(
            spec=make_spec(name="my-coffee", prefix="coffee", api="luckin"),
            client=FakeClient(),
            tools=(make_remote_tool("query-menu"),),
        ),
        DiscoveredServer(
            spec=make_spec(),
            client=FakeClient(),
            tools=(make_remote_tool("query-meals"),),
        ),
    ]

    registry, routes, healthy = build_registry(discovered)

    assert set(routes) == {"coffee_query_menu", "mcd_query_meals"}
    assert routes["coffee_query_menu"] == "1.0.0"
    assert healthy == {"local-profile-store", "my-coffee-dep", "mcd-mcp-dep"}
    assert registry.get("mcd_query_meals", "1.0.0").source == "mcp"


def test_build_registry_uses_policy_table_for_permissions() -> None:
    discovered = [
        DiscoveredServer(
            spec=make_spec(),
            client=FakeClient(),
            tools=(
                make_remote_tool("query-meals"),
                make_remote_tool("campaign-calendar"),
                make_remote_tool("create-order"),
            ),
        )
    ]

    registry, routes, _ = build_registry(discovered)

    meals = registry.get("mcd_query_meals", routes["mcd_query_meals"])
    calendar = registry.get("mcd_campaign_calendar", routes["mcd_campaign_calendar"])
    order = registry.get("mcd_create_order", routes["mcd_create_order"])

    assert (meals.policy.permission, meals.policy.risk) == ("mcd:read", "low")
    assert (calendar.policy.permission, calendar.policy.risk) == ("mcd:read", "low")
    assert (order.policy.permission, order.policy.risk) == ("mcd:order", "high")
    assert meals.policy.effect == "read"
    assert order.policy.effect == "commit"


def test_unknown_tool_is_fail_closed() -> None:
    discovered = [
        DiscoveredServer(
            spec=make_spec(),
            client=FakeClient(),
            tools=(make_remote_tool("mystery-tool"),),
        )
    ]

    registry, routes, _ = build_registry(discovered)
    tool = registry.get("mcd_mystery_tool", routes["mcd_mystery_tool"])

    assert tool.policy.permission == "mcd:unknown"
    assert tool.policy.risk == "high"
    assert tool.policy.effect == "unknown"
    # 不可判定副作用的工具不允许自动重试
    assert tool.policy.max_retries == 0


def test_luckin_camel_case_tools_hit_the_policy_table() -> None:
    """瑞幸的 camelCase 工具名要能查表命中，而不是退化成 unknown。"""
    discovered = [
        DiscoveredServer(
            spec=make_spec(name="my-coffee", prefix="coffee", api="luckin"),
            client=FakeClient(),
            tools=(
                make_remote_tool("queryShopList"),
                make_remote_tool("searchProductForMcp"),
                make_remote_tool("queryOrderDetailInfo"),
                make_remote_tool("previewOrder"),
                make_remote_tool("createOrder"),
                make_remote_tool("cancelOrder"),
            ),
        )
    ]

    registry, routes, _ = build_registry(discovered)

    def policy(remote: str) -> tuple[str, str]:
        name = f"coffee_{remote}"
        tool = registry.get(name, routes[name])
        return (tool.policy.permission, tool.policy.risk)

    assert policy("queryShopList") == ("coffee:read", "low")
    assert policy("searchProductForMcp") == ("coffee:read", "low")
    assert policy("queryOrderDetailInfo") == ("coffee:read", "low")
    assert policy("previewOrder") == ("coffee:order", "medium")
    assert policy("createOrder") == ("coffee:order", "high")
    assert policy("cancelOrder") == ("coffee:order", "high")


def test_mcd_kebab_case_tools_hit_the_policy_table() -> None:
    """麦当劳的 kebab-case 工具名要能查表命中。"""
    discovered = [
        DiscoveredServer(
            spec=make_spec(),
            client=FakeClient(),
            tools=(
                make_remote_tool("query-my-coupons"),
                make_remote_tool("calculate-price"),
                make_remote_tool("cancel-order"),
                make_remote_tool("delivery-create-address"),
            ),
        )
    ]

    registry, routes, _ = build_registry(discovered)

    def policy(remote: str) -> tuple[str, str]:
        name = f"mcd_{remote.replace('-', '_')}"
        tool = registry.get(name, routes[name])
        return (tool.policy.permission, tool.policy.risk)

    assert policy("query-my-coupons") == ("mcd:coupon", "low")
    assert policy("calculate-price") == ("mcd:read", "low")
    assert policy("cancel-order") == ("mcd:order", "high")
    assert policy("delivery-create-address") == ("mcd:profile:write", "high")


def test_unknown_camel_case_tool_is_classified_by_verb() -> None:
    """表里没有的 camelCase 工具也要能按动词兜底分类。"""
    discovered = [
        DiscoveredServer(
            spec=make_spec(name="my-coffee", prefix="coffee", api="luckin"),
            client=FakeClient(),
            tools=(make_remote_tool("querySomeNewThing"),),
        )
    ]

    registry, routes, _ = build_registry(discovered)
    tool = registry.get("coffee_querySomeNewThing", routes["coffee_querySomeNewThing"])

    assert (tool.policy.permission, tool.policy.risk) == ("coffee:read", "low")
    assert tool.policy.effect == "read"


def test_unknown_write_tool_is_classified_as_order() -> None:
    """写动作的兜底分类应落到下单权限。"""
    discovered = [
        DiscoveredServer(
            spec=make_spec(name="my-coffee", prefix="coffee", api="luckin"),
            client=FakeClient(),
            tools=(make_remote_tool("submitNewOrder"),),
        )
    ]

    registry, routes, _ = build_registry(discovered)
    tool = registry.get("coffee_submitNewOrder", routes["coffee_submitNewOrder"])

    assert (tool.policy.permission, tool.policy.risk) == ("coffee:order", "high")
    # 推断不出的写动作按不可逆处理：需要审批与确认，且不自动重试
    assert tool.policy.effect == "commit"
    assert tool.policy.needs_confirmation is True
    assert tool.policy.max_retries == 0


def test_build_registry_accepts_tuple_form() -> None:
    registry, routes, _ = build_registry(
        [(make_spec(), FakeClient(), (make_remote_tool("query-meals"),))]
    )

    assert set(routes) == {"mcd_query_meals"}


# ---------------------------------------------------------------- 入参模型


def test_json_schema_input_validates_against_remote_schema() -> None:
    model = JsonSchemaInput("mcd_query_meals", {"type": "object", "required": ["query"]})

    validated = model.model_validate({"query": "汉堡"})

    assert validated.model_dump() == {"query": "汉堡"}
    assert model.model_json_schema() == {"type": "object", "required": ["query"]}


def test_json_schema_input_rejects_invalid_arguments() -> None:
    model = JsonSchemaInput("mcd_query_meals", {"type": "object", "required": ["query"]})

    with pytest.raises(ValidationError):
        model.model_validate({"wrong": 1})


def test_json_schema_input_rejects_non_mapping() -> None:
    model = JsonSchemaInput("mcd_query_meals", {"type": "object"})

    with pytest.raises(ValidationError):
        model.model_validate(["not", "a", "mapping"])


# ---------------------------------------------------------------- handler


def test_handler_calls_remote_tool_with_its_own_name() -> None:
    client = FakeClient(
        result=CallToolResult(
            content=[TextContent(type="text", text="")],
            structured_content={"success": True, "code": 200, "data": {"ok": 1}},
        )
    )
    spec = make_spec()
    handler = make_mcp_handler(client, spec, "query-meals")

    result = asyncio.run(handler({"query": "汉堡"}, CONTEXT))

    assert client.calls == [("query-meals", {"query": "汉堡"})]
    assert result == {"ok": True, "data": {"ok": 1}}


def test_handler_wraps_transport_error_as_retryable() -> None:
    client = FakeClient(error=ConnectionError("连接被重置"))
    handler = make_mcp_handler(client, make_spec(), "query-meals")

    with pytest.raises(ToolBusinessError) as excinfo:
        asyncio.run(handler({"query": "汉堡"}, CONTEXT))

    assert excinfo.value.code == "MCP_TRANSPORT_ERROR"
    assert excinfo.value.retryable is True
    assert "mcd-mcp" in excinfo.value.message


# ---------------------------------------------------------------- 连接


async def _collect(specs: list[ServerSpec], connector: Any) -> list[str]:
    """跑一遍连接流程，返回连上的 Server 名。"""
    async with connect_servers(specs, connector=connector) as discovered:
        return [server.spec.name for server in discovered]


def test_single_server_failure_does_not_affect_others() -> None:
    specs = [make_spec(name="my-coffee"), make_spec(name="mcd-mcp")]

    async def connector(stack: Any, spec: ServerSpec) -> DiscoveredServer:
        if spec.name == "my-coffee":
            raise ConnectionError("连不上")
        return DiscoveredServer(spec=spec, client=FakeClient(), tools=())

    assert asyncio.run(_collect(specs, connector)) == ["mcd-mcp"]


def test_all_servers_failing_raises_runtime_error() -> None:
    specs = [make_spec(name="my-coffee"), make_spec(name="mcd-mcp")]

    async def connector(stack: Any, spec: ServerSpec) -> DiscoveredServer:
        raise ConnectionError("连不上")

    with pytest.raises(RuntimeError, match="没有可用的 MCP Server"):
        asyncio.run(_collect(specs, connector))


def test_connection_failure_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    specs = [make_spec(name="my-coffee"), make_spec(name="mcd-mcp")]

    async def connector(stack: Any, spec: ServerSpec) -> DiscoveredServer:
        if spec.name == "my-coffee":
            raise ConnectionError("连不上")
        return DiscoveredServer(spec=spec, client=FakeClient(), tools=())

    with caplog.at_level("ERROR"):
        asyncio.run(_collect(specs, connector))

    assert any("mcp_connect_failed" in record.message for record in caplog.records)


def test_internal_cancel_is_treated_as_server_failure() -> None:
    """MCP SDK 内部取消（远端断连）只算这台 Server 挂了，不拖垮整个进程。"""
    specs = [make_spec(name="my-coffee"), make_spec(name="mcd-mcp")]

    async def connector(stack: Any, spec: ServerSpec) -> DiscoveredServer:
        if spec.name == "my-coffee":
            raise asyncio.CancelledError("Cancelled via cancel scope 1bb96588360")
        return DiscoveredServer(spec=spec, client=FakeClient(), tools=())

    assert asyncio.run(_collect(specs, connector)) == ["mcd-mcp"]


def test_outer_cancel_is_not_swallowed() -> None:
    """外层取消（Ctrl+C）必须原样往上抛。"""
    specs = [make_spec(name="my-coffee")]

    async def connector(stack: Any, spec: ServerSpec) -> DiscoveredServer:
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(_collect(specs, connector))


def test_all_servers_cancelled_raises_runtime_error() -> None:
    """所有 Server 都被内部取消时，仍然抛 RuntimeError（而不是裸的 CancelledError）。"""
    specs = [make_spec(name="my-coffee")]

    async def connector(stack: Any, spec: ServerSpec) -> DiscoveredServer:
        raise asyncio.CancelledError("Cancelled via cancel scope abc")

    with pytest.raises(RuntimeError, match="没有可用的 MCP Server"):
        asyncio.run(_collect(specs, connector))