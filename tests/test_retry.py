"""runtime/executor.py 的有限重试测试。

重试的三条硬规则：
1. 只有「同参可重试」（retry_scope=same_args）的错误才由执行层重试；
2. 只有幂等工具才允许重试（写操作重放会重复下单）；
3. 重试次数有上限，且间隔按指数退避。
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Any

import pytest

from order_agent.runtime.contracts import (
    ExecutionContext,
    McpToolOutput,
    StrictModel,
    ToolBusinessError,
    ToolCall,
)
from order_agent.runtime.executor import ToolRuntime
from order_agent.runtime.policy import ToolPolicy
from order_agent.runtime.registry import ToolDefinition, ToolRegistry, ToolSnapshot


class EmptyArgs(StrictModel):
    """无入参工具的入参模型。"""


class FlakyHandler:
    """前 failures 次抛指定异常，之后正常返回。"""

    def __init__(self, failures: int, error: Exception) -> None:
        self.failures = failures
        self.error = error
        self.calls = 0

    async def __call__(
        self,
        params: Mapping[str, Any],
        context: ExecutionContext,
    ) -> Mapping[str, Any]:
        """记录调用次数，按需抛错。"""
        self.calls += 1
        if self.calls <= self.failures:
            raise self.error
        return {"ok": True}


class SlowHandler:
    """永远等不到结果的处理器。"""

    def __init__(self) -> None:
        self.calls = 0

    async def __call__(
        self,
        params: Mapping[str, Any],
        context: ExecutionContext,
    ) -> Mapping[str, Any]:
        """挂起直到被取消。"""
        self.calls += 1
        await asyncio.Event().wait()
        return {"ok": True}


class DisablingHandler:
    """第一次调用就把工具禁用，然后抛可重试错误。

    模拟“退避窗口里工具被禁用”的场景：重试前必须重查闸门 3。
    """

    def __init__(self) -> None:
        self.calls = 0
        self.disable: Any = None

    async def __call__(
        self,
        params: Mapping[str, Any],
        context: ExecutionContext,
    ) -> Mapping[str, Any]:
        """禁用工具后抛出同参可重试错误。"""
        self.calls += 1
        if self.disable is not None:
            self.disable()
        raise ToolBusinessError(
            "MCP_TRANSPORT_ERROR", "链路抖动", retry_scope="same_args"
        )


@pytest.fixture(autouse=True)
def _record_backoff(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """把 asyncio.sleep 换成记录器：既不真的等，又能断言退避间隔。"""
    delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    return delays


def _tool(handler: Any, **policy_overrides: Any) -> ToolDefinition:
    """构造一个用于重试测试的工具。"""
    policy_kwargs: dict[str, Any] = {
        "effect": "read",
        "risk": "low",
        "permission": "menu:read",
        "timeout_s": 1.0,
    }
    policy_kwargs.update(policy_overrides)
    return ToolDefinition(
        name="flaky",
        version="1.0.0",
        description="会失败的工具",
        input_model=EmptyArgs,
        output_model=McpToolOutput,
        handler=handler,
        policy=ToolPolicy(**policy_kwargs),
    )


def _invoke(tool: ToolDefinition, approved: frozenset[str] = frozenset()) -> Any:
    """用单个工具跑一次 invoke。"""
    registry = ToolRegistry()
    registry.register(tool)
    snapshot = registry.snapshot({tool.name: tool.version}, {tool.name: True})
    runtime = ToolRuntime({tool.name: True}, healthy_dependencies=set())
    context = ExecutionContext(
        user_id="u-1",
        tenant_id="t-1",
        permissions=frozenset({tool.policy.permission}),
        approved_call_ids=approved,
    )
    call = ToolCall(id="call-1", name=tool.name, arguments={})
    return asyncio.run(runtime.invoke(snapshot, call, context))


def test_same_args_error_is_retried_until_success() -> None:
    """同参可重试的错误：第一次失败后重试并成功。"""
    handler = FlakyHandler(
        failures=1,
        error=ToolBusinessError("MCP_TRANSPORT_ERROR", "链路抖动", retry_scope="same_args"),
    )
    tool = _tool(handler, max_retries=1)

    result = _invoke(tool)

    assert result.is_error is False
    assert handler.calls == 2


def test_retry_stops_at_max_retries() -> None:
    """重试次数有上限，不会无限重放。"""
    handler = FlakyHandler(
        failures=99,
        error=ToolBusinessError("MCP_TRANSPORT_ERROR", "链路抖动", retry_scope="same_args"),
    )
    tool = _tool(handler, max_retries=2)

    result = _invoke(tool)

    assert result.is_error is True
    assert result.error is not None
    assert result.error.code == "MCP_TRANSPORT_ERROR"
    assert handler.calls == 3


def test_backoff_grows_exponentially(_record_backoff: list[float]) -> None:
    """重试间隔按指数退避增长。"""
    handler = FlakyHandler(
        failures=99,
        error=ToolBusinessError("MCP_TRANSPORT_ERROR", "链路抖动", retry_scope="same_args"),
    )
    tool = _tool(handler, max_retries=2, retry_backoff_s=0.5)

    _invoke(tool)

    assert _record_backoff == [0.5, 1.0]


def test_non_idempotent_tool_is_never_replayed() -> None:
    """有副作用的写操作即使报同参错误也不重放。"""
    handler = FlakyHandler(
        failures=99,
        error=ToolBusinessError("MCP_TRANSPORT_ERROR", "链路抖动", retry_scope="same_args"),
    )
    tool = _tool(handler, effect="write")

    # 写操作要先拿到审批凭证才能进入执行阶段
    result = _invoke(tool, approved=frozenset({"call-1"}))

    assert result.is_error is True
    assert handler.calls == 1


def test_new_args_scope_is_left_to_the_model() -> None:
    """换参数重试是模型的活，执行层不插手。"""
    handler = FlakyHandler(
        failures=99,
        error=ToolBusinessError("INVALID_ARGUMENT", "参数不对", retry_scope="new_args"),
    )
    tool = _tool(handler, max_retries=1)

    _invoke(tool)

    assert handler.calls == 1


def test_after_recovery_scope_is_left_to_the_caller() -> None:
    """等状态恢复的重试由调用方决定，执行层不插手。"""
    handler = FlakyHandler(
        failures=99,
        error=ToolBusinessError("MCP_RATE_LIMITED", "限流", retry_scope="after_recovery"),
    )
    tool = _tool(handler, max_retries=1)

    _invoke(tool)

    assert handler.calls == 1


def test_timeout_is_retried_for_idempotent_tool() -> None:
    """超时属于同参可重试，幂等工具会重试一次。"""
    handler = SlowHandler()
    tool = _tool(handler, max_retries=1, timeout_s=0.05)

    result = _invoke(tool)

    assert result.is_error is True
    assert result.error is not None
    assert result.error.code == "TIMEOUT"
    assert handler.calls == 2


def test_cancellation_is_not_swallowed() -> None:
    """取消必须往上传播，不能被当成普通失败。"""

    async def cancelled(
        params: Mapping[str, Any],
        context: ExecutionContext,
    ) -> Mapping[str, Any]:
        raise asyncio.CancelledError

    tool = _tool(cancelled)

    with pytest.raises(asyncio.CancelledError):
        _invoke(tool)


def test_disabled_tool_is_not_replayed_during_retry() -> None:
    """重试期间工具被禁用时不再重放，直接返回 TOOL_DISABLED。"""
    handler = DisablingHandler()
    tool = _tool(handler, max_retries=1)

    registry = ToolRegistry()
    registry.register(tool)
    snapshot = registry.snapshot({tool.name: tool.version}, {tool.name: True})
    runtime = ToolRuntime({tool.name: True}, healthy_dependencies=set())
    handler.disable = lambda: runtime.set_tool_enabled(tool.name, False)

    context = ExecutionContext(
        user_id="u-1",
        tenant_id="t-1",
        permissions=frozenset({tool.policy.permission}),
    )
    call = ToolCall(id="call-1", name=tool.name, arguments={})

    result = asyncio.run(runtime.invoke(snapshot, call, context))

    assert result.is_error is True
    assert result.error is not None
    assert result.error.code == "TOOL_DISABLED"
    # 被禁用后不再重放：handler 只被调用过一次
    assert handler.calls == 1
