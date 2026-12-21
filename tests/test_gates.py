"""runtime/executor.py 的八道闸门测试。

用假 ToolDefinition 与假 handler，逐个触发八道闸门；
不执行任何真实工具。
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from typing import Any

import pytest

from order_agent.runtime.contracts import (
    ExecutionContext,
    McpToolOutput,
    StrictModel,
    ToolCall,
    ToolResultMessage,
)
from order_agent.runtime.executor import ToolRuntime
from order_agent.runtime.policy import ToolPolicy
from order_agent.runtime.registry import (
    ToolDefinition,
    ToolRegistry,
    ToolSnapshot,
)


class MenuQuery(StrictModel):
    """测试用的入参模型。"""

    store: str


class RecordingHandler:
    """记录调用次数的假处理器。"""

    def __init__(self) -> None:
        self.calls: list[Mapping[str, Any]] = []

    async def __call__(
        self,
        params: Mapping[str, Any],
        context: ExecutionContext,
    ) -> Mapping[str, Any]:
        self.calls.append(params)
        return {"ok": True}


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


def _tool(handler: Any = None, **overrides: Any) -> ToolDefinition:
    """构造一个测试用的 ToolDefinition。"""
    kwargs: dict[str, Any] = {
        "name": "get_menu",
        "version": "1.0.0",
        "description": "查询门店菜单",
        "input_model": MenuQuery,
        "output_model": McpToolOutput,
        "handler": handler or RecordingHandler(),
        "policy": _policy(),
    }
    kwargs.update(overrides)
    return ToolDefinition(**kwargs)


def _snapshot(tool: ToolDefinition, enabled: Mapping[str, bool]) -> ToolSnapshot:
    """用真实注册表生成快照。"""
    registry = ToolRegistry()
    registry.register(tool)
    return registry.snapshot({tool.name: tool.version}, enabled)


def _call(**overrides: Any) -> ToolCall:
    """构造一次工具调用。"""
    kwargs: dict[str, Any] = {
        "id": "call-1",
        "name": "get_menu",
        "arguments": {"store": "A"},
    }
    kwargs.update(overrides)
    return ToolCall(**kwargs)


def _context(
    permissions: frozenset[str] = frozenset({"menu:read"}),
    approved: frozenset[str] = frozenset(),
    confirmed: frozenset[str] = frozenset(),
) -> ExecutionContext:
    """构造一个执行上下文。"""
    return ExecutionContext(
        user_id="u-1",
        tenant_id="t-1",
        permissions=permissions,
        approved_call_ids=approved,
        confirmed_call_ids=confirmed,
    )


def _invoke(
    runtime: ToolRuntime,
    snapshot: ToolSnapshot,
    call: ToolCall,
    context: ExecutionContext,
) -> ToolResultMessage:
    """跑一次 invoke（同步测试里用 asyncio.run 驱动协程）。"""
    return asyncio.run(runtime.invoke(snapshot, call, context))


def _assert_error(
    result: ToolResultMessage,
    code: str,
    retry_scope: str = "never",
) -> None:
    """断言错误结果的 code / retry_scope / content。"""
    assert result.is_error is True
    assert result.error is not None
    assert result.error.code == code
    assert result.error.retry_scope == retry_scope
    assert result.error.retryable is (retry_scope != "never")
    assert json.loads(result.content) == {
        "code": code,
        "message": result.error.message,
        "retry_scope": retry_scope,
    }


def test_gate1_tool_not_found() -> None:
    """闸门 1：工具不在快照里 -> TOOL_NOT_FOUND。"""
    runtime = ToolRuntime(enabled={}, healthy_dependencies=set())

    result = _invoke(
        runtime,
        ToolSnapshot(tools={}),
        _call(name="missing"),
        _context(),
    )

    _assert_error(result, "TOOL_NOT_FOUND")
    assert result.tool_call_id == "call-1"
    assert result.tool_name == "missing"


def test_gate2_denied_tool_is_blocked() -> None:
    """闸门 2：工具被策略拉黑 -> TOOL_DENIED。"""
    tool = _tool(policy=_policy(denied=True))
    snapshot = _snapshot(tool, {"get_menu": True})
    runtime = ToolRuntime(enabled={"get_menu": True}, healthy_dependencies=set())

    result = _invoke(runtime, snapshot, _call(), _context())

    _assert_error(result, "TOOL_DENIED")


def test_gate2_denied_beats_disabled() -> None:
    """闸门 2：拉黑优先于禁用，先命中的闸门生效。"""
    tool = _tool(policy=_policy(denied=True))
    snapshot = _snapshot(tool, {"get_menu": True})
    runtime = ToolRuntime(enabled={"get_menu": False}, healthy_dependencies=set())

    result = _invoke(runtime, snapshot, _call(), _context())

    _assert_error(result, "TOOL_DENIED")


def test_gate3_tool_disabled() -> None:
    """闸门 3：工具被关掉 -> TOOL_DISABLED。"""
    tool = _tool()
    snapshot = _snapshot(tool, {"get_menu": True})
    runtime = ToolRuntime(enabled={"get_menu": False}, healthy_dependencies=set())

    result = _invoke(runtime, snapshot, _call(), _context())

    _assert_error(result, "TOOL_DISABLED")


def test_gate4_invalid_argument() -> None:
    """闸门 4：入参校验失败 -> INVALID_ARGUMENT，details 只记错误条数。"""
    tool = _tool()
    snapshot = _snapshot(tool, {"get_menu": True})
    runtime = ToolRuntime(enabled={"get_menu": True}, healthy_dependencies=set())

    result = _invoke(runtime, snapshot, _call(arguments={}), _context())

    _assert_error(result, "INVALID_ARGUMENT", retry_scope="new_args")
    assert result.details == {"validation_errors": 1}


def test_gate5_permission_denied() -> None:
    """闸门 5：缺少权限 -> PERMISSION_DENIED。"""
    tool = _tool()
    snapshot = _snapshot(tool, {"get_menu": True})
    runtime = ToolRuntime(enabled={"get_menu": True}, healthy_dependencies=set())

    result = _invoke(
        runtime,
        snapshot,
        _call(),
        _context(permissions=frozenset({"order:create"})),
    )

    _assert_error(result, "PERMISSION_DENIED")


def test_gate6_approval_required() -> None:
    """闸门 6：高风险工具未批准 -> APPROVAL_REQUIRED。"""
    tool = _tool(policy=_policy(risk="high"))
    snapshot = _snapshot(tool, {"get_menu": True})
    runtime = ToolRuntime(enabled={"get_menu": True}, healthy_dependencies=set())

    result = _invoke(runtime, snapshot, _call(), _context())

    _assert_error(result, "APPROVAL_REQUIRED")


def test_gate6_approved_passes_gate() -> None:
    """闸门 6：已批准的调用可以进入执行阶段。"""
    tool = _tool(policy=_policy(risk="high"))
    snapshot = _snapshot(tool, {"get_menu": True})
    runtime = ToolRuntime(enabled={"get_menu": True}, healthy_dependencies=set())

    result = _invoke(
        runtime,
        snapshot,
        _call(),
        _context(approved=frozenset({"call-1"})),
    )

    assert result.is_error is False
    assert result.error is None
    assert json.loads(result.content) == {"ok": True, "data": None}


def test_gate6_write_tool_needs_approval() -> None:
    """闸门 6：有副作用的写工具即使风险低也要审批。"""
    tool = _tool(policy=_policy(effect="write"))
    snapshot = _snapshot(tool, {"get_menu": True})
    runtime = ToolRuntime(enabled={"get_menu": True}, healthy_dependencies=set())

    result = _invoke(runtime, snapshot, _call(), _context())

    _assert_error(result, "APPROVAL_REQUIRED")


def test_gate7_confirmation_required() -> None:
    """闸门 7：不可逆工具缺用户确认 -> CONFIRMATION_REQUIRED。"""
    tool = _tool(policy=_policy(effect="commit", risk="high"))
    snapshot = _snapshot(tool, {"get_menu": True})
    runtime = ToolRuntime(enabled={"get_menu": True}, healthy_dependencies=set())

    result = _invoke(
        runtime,
        snapshot,
        _call(),
        _context(approved=frozenset({"call-1"})),
    )

    _assert_error(result, "CONFIRMATION_REQUIRED")


def test_gate7_confirmed_passes_gate() -> None:
    """闸门 7：审批与确认都拿到时进入执行阶段。"""
    tool = _tool(policy=_policy(effect="commit", risk="high"))
    snapshot = _snapshot(tool, {"get_menu": True})
    runtime = ToolRuntime(enabled={"get_menu": True}, healthy_dependencies=set())

    result = _invoke(
        runtime,
        snapshot,
        _call(),
        _context(approved=frozenset({"call-1"}), confirmed=frozenset({"call-1"})),
    )

    assert result.is_error is False
    assert result.error is None


def test_gate8_dependency_unavailable() -> None:
    """闸门 8：依赖不健康 -> DEPENDENCY_UNAVAILABLE，等恢复后可重试。"""
    tool = _tool(policy=_policy(dependencies=("menu_server",)))
    snapshot = _snapshot(tool, {"get_menu": True})
    runtime = ToolRuntime(enabled={"get_menu": True}, healthy_dependencies=set())

    result = _invoke(runtime, snapshot, _call(), _context())

    _assert_error(result, "DEPENDENCY_UNAVAILABLE", retry_scope="after_recovery")


def test_gate8_healthy_dependency_passes_gate() -> None:
    """闸门 8：依赖健康时进入执行阶段。"""
    tool = _tool(policy=_policy(dependencies=("menu_server",)))
    snapshot = _snapshot(tool, {"get_menu": True})
    runtime = ToolRuntime(
        enabled={"get_menu": True},
        healthy_dependencies={"menu_server"},
    )

    result = _invoke(runtime, snapshot, _call(), _context())

    assert result.is_error is False
    assert result.error is None
    assert json.loads(result.content) == {"ok": True, "data": None}


def test_enabled_disabled_after_snapshot_is_still_blocked() -> None:
    """TOCTOU：快照之后把开关改成 False，invoke 仍能拦下。"""
    enabled: dict[str, bool] = {"get_menu": True}
    tool = _tool()
    snapshot = _snapshot(tool, enabled)
    runtime = ToolRuntime(enabled, healthy_dependencies=set())

    # 快照已生成，此时才把工具关掉
    enabled["get_menu"] = False

    result = _invoke(runtime, snapshot, _call(), _context())

    _assert_error(result, "TOOL_DISABLED")


def test_gate_blocks_before_handler_is_called() -> None:
    """任何一道闸门拦截时，handler 都不会被调用。"""
    handler = RecordingHandler()
    tool = _tool(handler=handler)
    snapshot = _snapshot(tool, {"get_menu": True})
    runtime = ToolRuntime(enabled={"get_menu": True}, healthy_dependencies=set())

    result = _invoke(runtime, snapshot, _call(arguments={}), _context())

    assert result.error is not None
    assert result.error.code == "INVALID_ARGUMENT"
    assert handler.calls == []


def test_gates_run_in_order() -> None:
    """多个条件同时不满足时，先命中的闸门生效。"""
    tool = _tool(policy=_policy(risk="high", dependencies=("menu_server",)))
    snapshot = _snapshot(tool, {"get_menu": True})
    runtime = ToolRuntime(enabled={"get_menu": True}, healthy_dependencies=set())

    # 同时缺权限、缺批准、依赖不健康：权限闸门在前
    result = _invoke(
        runtime,
        snapshot,
        _call(),
        _context(permissions=frozenset()),
    )

    _assert_error(result, "PERMISSION_DENIED")