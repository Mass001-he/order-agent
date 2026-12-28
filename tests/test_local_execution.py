"""本地工具的执行链路测试：注册 -> 闸门 -> 执行 -> 出参校验。"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from typing import Any

import pytest

from order_agent.runtime.contracts import (
    DrinkPreferenceOutput,
    EmptyInput,
    ExecutionContext,
    McpToolOutput,
    ToolBusinessError,
    ToolCall,
    UserLocationOutput,
)
from order_agent.runtime.executor import ToolRuntime
from order_agent.runtime.policy import ToolPolicy
from order_agent.runtime.registry import ToolDefinition, ToolRegistry, ToolSnapshot
from order_agent.runtime.results import RawToolResult
from order_agent.tools.local import build_local_tools

HEALTHY_DEPENDENCIES = {"local-profile-store"}


def _context(
    user_id: str = "cust-1001",
    permissions: frozenset[str] = frozenset({"profile:read"}),
) -> ExecutionContext:
    return ExecutionContext(
        user_id=user_id,
        tenant_id="t-1",
        permissions=permissions,
    )


def _call(name: str, arguments: dict[str, Any] | None = None) -> ToolCall:
    return ToolCall(id="call-1", name=name, arguments=arguments or {})


def _setup(
    enabled: dict[str, bool] | None = None,
) -> tuple[ToolRuntime, ToolSnapshot]:
    """注册本地工具并生成快照。"""
    tools = build_local_tools()
    registry = ToolRegistry()
    for tool in tools:
        registry.register(tool)

    routes = {tool.name: tool.version for tool in tools}
    if enabled is None:
        enabled = {name: True for name in routes}

    snapshot = registry.snapshot(routes, enabled)
    runtime = ToolRuntime(enabled, healthy_dependencies=set(HEALTHY_DEPENDENCIES))
    return runtime, snapshot


def _invoke(
    runtime: ToolRuntime,
    snapshot: ToolSnapshot,
    call: ToolCall,
    context: ExecutionContext,
) -> RawToolResult:
    return asyncio.run(runtime.invoke(snapshot, call, context))


def _policy(**overrides: Any) -> ToolPolicy:
    """构造一个测试用的 ToolPolicy。"""
    kwargs: dict[str, Any] = {
        "effect": "read",
        "risk": "low",
        "permission": "profile:read",
        "timeout_s": 1.0,
    }
    kwargs.update(overrides)
    return ToolPolicy(**kwargs)


def _custom_tool(handler: Any, **overrides: Any) -> ToolDefinition:
    """构造一个用于异常路径测试的工具。"""
    kwargs: dict[str, Any] = {
        "name": "custom",
        "version": "1.0.0",
        "description": "测试用工具",
        "input_model": EmptyInput,
        "output_model": McpToolOutput,
        "handler": handler,
        "policy": _policy(),
    }
    kwargs.update(overrides)
    return ToolDefinition(**kwargs)


def _invoke_custom(
    tool: ToolDefinition,
    context: ExecutionContext,
) -> RawToolResult:
    """用单个自定义工具跑一次 invoke。"""
    registry = ToolRegistry()
    registry.register(tool)
    snapshot = registry.snapshot({tool.name: tool.version}, {tool.name: True})
    runtime = ToolRuntime({tool.name: True}, healthy_dependencies=set())
    return _invoke(runtime, snapshot, _call(tool.name), context)


def test_local_get_user_location() -> None:
    """本地位置工具返回 UserLocationOutput。"""
    runtime, snapshot = _setup()

    result = _invoke(
        runtime,
        snapshot,
        _call("local_get_user_location"),
        _context(),
    )

    assert result.is_error is False
    assert result.error is None

    location = UserLocationOutput.model_validate(result.payload)
    assert location.city == "北京"
    assert location.area == "朝阳门"
    assert location.longitude == 116.427
    assert location.latitude == 39.911

    # 工具元数据在原始结果顶层字段，details 仅放附加事实
    assert result.version == "1.0.0"
    assert result.risk == "low"
    assert result.effect == "read"
    assert result.source == "local"
    assert result.details == {}


def test_local_get_drink_preference() -> None:
    """本地偏好工具返回 DrinkPreferenceOutput，note 是提示语。"""
    runtime, snapshot = _setup()

    result = _invoke(
        runtime,
        snapshot,
        _call("local_get_drink_preference"),
        _context(),
    )

    assert result.is_error is False

    preference = DrinkPreferenceOutput.model_validate(result.payload)
    assert preference.favorite_product == "生椰拿铁"
    assert preference.cup_size == "大杯"
    assert preference.temperature == "热"
    assert preference.sweetness == "不另外加糖"
    assert preference.note


def test_unknown_user_gets_default_profile() -> None:
    """未知 user_id 返回安全默认值而不是报错。"""
    runtime, snapshot = _setup()

    result = _invoke(
        runtime,
        snapshot,
        _call("local_get_user_location"),
        _context(user_id="cust-unknown"),
    )

    assert result.is_error is False

    location = UserLocationOutput.model_validate(result.payload)
    assert location.area == "默认区域"
    assert location.longitude == 116.3975
    assert location.latitude == 39.9087


def test_missing_permission_is_denied() -> None:
    """缺 profile:read 权限 -> PERMISSION_DENIED。"""
    runtime, snapshot = _setup()

    result = _invoke(
        runtime,
        snapshot,
        _call("local_get_user_location"),
        _context(permissions=frozenset()),
    )

    assert result.is_error is True
    assert result.error is not None
    assert result.error.code == "PERMISSION_DENIED"
    assert result.error.retryable is False


def test_handler_exception_becomes_execution_failed() -> None:
    """handler 抛 RuntimeError -> EXECUTION_FAILED，不可重试。"""

    async def boom(params: Mapping[str, Any], context: ExecutionContext) -> Any:
        raise RuntimeError("炸了")

    result = _invoke_custom(_custom_tool(boom), _context())

    assert result.is_error is True
    assert result.error is not None
    assert result.error.code == "EXECUTION_FAILED"
    assert result.error.retryable is False


def test_handler_timeout_is_retryable() -> None:
    """handler 超时 -> TIMEOUT，属于同参可重试。"""

    async def slow(params: Mapping[str, Any], context: ExecutionContext) -> Any:
        await asyncio.sleep(1.0)
        return {"ok": True}

    result = _invoke_custom(
        _custom_tool(slow, policy=_policy(timeout_s=0.05)),
        _context(),
    )

    assert result.error is not None
    assert result.error.code == "TIMEOUT"
    assert result.error.retry_scope == "same_args"
    assert result.error.retryable is True


def test_business_error_keeps_its_code() -> None:
    """ToolBusinessError 保留自己的 code / message / retry_scope。"""

    async def refuse(params: Mapping[str, Any], context: ExecutionContext) -> Any:
        raise ToolBusinessError(
            "OUT_OF_STOCK",
            "生椰拿铁已售罄",
            retry_scope="same_args",
        )

    result = _invoke_custom(_custom_tool(refuse), _context())

    assert result.error is not None
    assert result.error.code == "OUT_OF_STOCK"
    assert result.error.message == "生椰拿铁已售罄"
    assert result.error.retry_scope == "same_args"
    assert result.error.retryable is True


def test_invalid_output_is_rejected() -> None:
    """handler 返回值不符合出参契约 -> INVALID_OUTPUT。"""

    async def wrong(params: Mapping[str, Any], context: ExecutionContext) -> Any:
        return {"unexpected": 1}

    result = _invoke_custom(
        _custom_tool(wrong, output_model=UserLocationOutput),
        _context(),
    )

    assert result.error is not None
    assert result.error.code == "INVALID_OUTPUT"
    # details 只记错误条数，不外泄完整错误列表
    assert set(result.details) == {"validation_errors"}
    assert result.details["validation_errors"] >= 1


def test_local_tools_are_registered_with_expected_metadata() -> None:
    """本地工具的权限、风险、超时、依赖与来源符合约定。"""
    tools = {tool.name: tool for tool in build_local_tools()}

    assert set(tools) == {
        "local_get_user_location",
        "local_get_drink_preference",
        "local_transfer",
        "finish_task",
    }
    for name in ("local_get_user_location", "local_get_drink_preference"):
        tool = tools[name]
        assert tool.policy.permission == "profile:read"
        assert tool.policy.risk == "low"
        assert tool.policy.effect == "read"
        assert tool.policy.timeout_s == 1.0
        assert tool.policy.dependencies == ("local-profile-store",)
        assert tool.source == "local"
        assert tool.precheck is None

    transfer = tools["local_transfer"]
    assert transfer.policy.permission == "transfer:execute"
    assert transfer.policy.risk == "high"
    assert transfer.policy.effect == "commit"
    assert transfer.policy.timeout_s == 3.0
    assert transfer.policy.dependencies == ()
    assert transfer.policy.needs_approval is True
    assert transfer.policy.needs_confirmation is True
    assert transfer.policy.max_retries == 0
    assert transfer.source == "local"
    assert transfer.precheck is not None

    # 完成宣告工具：terminal=True、免审批、无前置依赖
    finish = tools["finish_task"]
    assert finish.policy.permission == "task:finish"
    assert finish.policy.risk == "low"
    assert finish.policy.effect == "read"
    assert finish.policy.dependencies == ()
    assert finish.policy.needs_approval is False
    assert finish.source == "local"
    assert finish.terminal is True