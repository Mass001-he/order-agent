"""runtime/registry.py 的注册与发现测试。"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any

import pytest

from order_agent.runtime.contracts import (
    ExecutionContext,
    McpToolOutput,
    StrictModel,
)
from order_agent.runtime.policy import ToolPolicy
from order_agent.runtime.registry import (
    ToolDefinition,
    ToolRegistry,
    ToolSnapshot,
)


class MenuQuery(StrictModel):
    """测试用的入参模型。"""

    store: str


async def _handler(
    params: Mapping[str, Any],
    context: ExecutionContext,
) -> Mapping[str, Any]:
    """测试用的处理器。"""
    return {"ok": True, "params": dict(params)}


def _policy(**overrides: Any) -> ToolPolicy:
    """构造一个测试用的 ToolPolicy。"""
    kwargs: dict[str, Any] = {
        "effect": "read",
        "risk": "low",
        "permission": "menu:read",
        "timeout_s": 5.0,
    }
    kwargs.update(overrides)
    return ToolPolicy(**kwargs)


def _tool(**overrides: Any) -> ToolDefinition:
    """构造一个测试用的 ToolDefinition。"""
    kwargs: dict[str, Any] = {
        "name": "get_menu",
        "version": "1.0.0",
        "description": "查询门店菜单",
        "input_model": MenuQuery,
        "output_model": McpToolOutput,
        "handler": _handler,
        "policy": _policy(),
    }
    kwargs.update(overrides)
    return ToolDefinition(**kwargs)


def test_duplicate_name_and_version_raises() -> None:
    """同名同版本重复注册抛 ValueError。"""
    registry = ToolRegistry()
    registry.register(_tool())

    with pytest.raises(ValueError, match="duplicate tool"):
        registry.register(_tool())


def test_same_name_different_version_allowed() -> None:
    """同名不同版本可以共存。"""
    registry = ToolRegistry()
    registry.register(_tool(version="1.0.0"))
    registry.register(_tool(version="2.0.0"))

    assert registry.get("get_menu", "1.0.0").version == "1.0.0"
    assert registry.get("get_menu", "2.0.0").version == "2.0.0"


@pytest.mark.parametrize(
    "overrides",
    [
        {"name": ""},
        {"name": "   "},
        {"version": ""},
    ],
)
def test_register_rejects_invalid_definition(overrides: dict[str, Any]) -> None:
    """name / version 为空时抛 ValueError。"""
    registry = ToolRegistry()

    with pytest.raises(ValueError):
        registry.register(_tool(**overrides))


@pytest.mark.parametrize(
    "policy_kwargs",
    [
        {"timeout_s": 0},
        {"timeout_s": -1.0},
        {"max_retries": -1},
    ],
)
def test_policy_rejects_invalid_values(policy_kwargs: dict[str, Any]) -> None:
    """策略里的超时与重试次数不合法时抛 ValueError。"""
    with pytest.raises(ValueError):
        _policy(**policy_kwargs)


def test_snapshot_filters_by_routes_and_enabled() -> None:
    """snapshot 只返回 routes 里且 enabled=True 的工具。"""
    registry = ToolRegistry()
    registry.register(_tool(name="get_menu", version="1.0.0"))
    registry.register(_tool(name="get_menu", version="2.0.0"))
    registry.register(_tool(name="create_order", version="1.0.0"))

    snapshot = registry.snapshot(
        routes={"get_menu": "2.0.0", "create_order": "1.0.0"},
        enabled={"get_menu": True, "create_order": False},
    )

    assert set(snapshot.tools) == {"get_menu"}
    assert snapshot.tools["get_menu"].version == "2.0.0"


def test_snapshot_skips_tools_missing_from_enabled() -> None:
    """未出现在 enabled 里的工具视为未启用并跳过。"""
    registry = ToolRegistry()
    registry.register(_tool())

    snapshot = registry.snapshot(routes={"get_menu": "1.0.0"}, enabled={})

    assert snapshot.tools == {}


def test_snapshot_raises_for_unregistered_tool() -> None:
    """routes 中启用的工具未注册时抛 KeyError。"""
    registry = ToolRegistry()

    with pytest.raises(KeyError, match="tool not registered: get_menu@1.0.0"):
        registry.snapshot(
            routes={"get_menu": "1.0.0"},
            enabled={"get_menu": True},
        )


def test_snapshot_tools_are_read_only() -> None:
    """snapshot.tools 是只读的，赋值抛 TypeError。"""
    registry = ToolRegistry()
    registry.register(_tool())
    snapshot = registry.snapshot(
        routes={"get_menu": "1.0.0"},
        enabled={"get_menu": True},
    )

    with pytest.raises(TypeError):
        snapshot.tools["other"] = _tool(name="other")  # type: ignore[index]


def test_provider_tools_matches_openai_function_calling() -> None:
    """provider_tools() 输出符合 OpenAI function calling 格式。"""
    registry = ToolRegistry()
    registry.register(_tool())
    snapshot = registry.snapshot(
        routes={"get_menu": "1.0.0"},
        enabled={"get_menu": True},
    )

    assert snapshot.provider_tools() == [
        {
            "type": "function",
            "function": {
                "name": "get_menu",
                "description": "查询门店菜单",
                "parameters": MenuQuery.model_json_schema(),
            },
        }
    ]


def test_tool_definition_schema() -> None:
    """ToolDefinition.schema() 用入参模型的 JSON Schema 作为 parameters。"""
    schema = _tool().schema()

    assert schema.name == "get_menu"
    assert schema.description == "查询门店菜单"
    assert schema.parameters == MenuQuery.model_json_schema()


def test_tool_definition_defaults() -> None:
    """policy.dependencies 默认为空元组，source 默认为 local。"""
    tool = _tool()

    assert tool.policy.dependencies == ()
    assert tool.source == "local"


def test_snapshot_is_frozen() -> None:
    """ToolSnapshot 本身也是冻结的。"""
    snapshot = ToolSnapshot(tools={})

    with pytest.raises(dataclasses.FrozenInstanceError):
        snapshot.tools = {}  # type: ignore[misc]