"""MCP 工具超时与取消的回归测试（mock MCP client，不联网）。

覆盖点：
1. 只读 MCP 工具超时：TIMEOUT/same_args，runtime 取消在飞调用并按策略重试；
2. 不可逆 MCP 工具（commit）超时：不重放，只调用一次；
3. 客户端自己抛 anyio 内部取消：仍按传输层故障归类（MCP_TRANSPORT_ERROR）；
4. runtime 取消在飞 MCP 调用时，SDK 抛出带 anyio 前缀的 CancelledError
   不能被误判为链路故障（外部取消优先），超时返回 TIMEOUT；
5. handler 任务被外部取消时原样上抛 CancelledError，不转成 ToolBusinessError；
6. 中止信号触发时在飞的 MCP 调用及时返回 ABORTED。
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest

from order_agent.abort import AbortController, AbortSignal
from order_agent.mcp.config import ServerSpec
from order_agent.mcp.setup import make_mcp_handler
from order_agent.runtime.contracts import (
    EmptyInput,
    ExecutionContext,
    McpToolOutput,
    ToolCall,
)
from order_agent.runtime.executor import ToolRuntime
from order_agent.runtime.policy import ToolPolicy
from order_agent.runtime.registry import ToolDefinition, ToolRegistry

SPEC = ServerSpec(
    name="my-coffee",
    url="https://example.test/mcp",
    headers={},
    prefix="coffee",
    api="luckin",
    dependency="luckin-mcp",
    max_chars=8000,
)
TOOL_NAME = "coffee_query_menu"


def _context(
    *,
    signal: AbortSignal | None = None,
    needs_credentials: bool = False,
) -> ExecutionContext:
    """构造执行上下文；commit 工具需要预置审批/确认凭证。"""
    approved = frozenset({"call-1"}) if needs_credentials else frozenset()
    confirmed = frozenset({"call-1"}) if needs_credentials else frozenset()
    return ExecutionContext(
        user_id="u-1",
        tenant_id="t-1",
        permissions=frozenset({"coffee:read", "coffee:order"}),
        approved_call_ids=approved,
        confirmed_call_ids=confirmed,
        signal=signal,
    )


def _runtime_with_tool(
    client: Any,
    *,
    effect: str = "read",
    max_retries: int | None = None,
    timeout_s: float = 0.05,
    abort_grace_s: float = 1.0,
) -> tuple[ToolRuntime, Any, ToolCall]:
    """把假 MCP client 包成 handler，装配 runtime 与快照。"""
    handler = make_mcp_handler(client, SPEC, "query-menu")
    policy_kwargs: dict[str, Any] = {
        "effect": effect,
        "risk": "low" if effect == "read" else "high",
        "permission": "coffee:read" if effect == "read" else "coffee:order",
        "timeout_s": timeout_s,
        "retry_backoff_s": 0.0,
    }
    if max_retries is not None:
        policy_kwargs["max_retries"] = max_retries
    tool = ToolDefinition(
        name=TOOL_NAME,
        version="1.0.0",
        description="远端菜单查询",
        input_model=EmptyInput,
        output_model=McpToolOutput,
        handler=handler,
        policy=ToolPolicy(**policy_kwargs),
        source="mcp",
        server=SPEC.name,
    )
    registry = ToolRegistry()
    registry.register(tool)
    snapshot = registry.snapshot({tool.name: tool.version}, {tool.name: True})
    runtime = ToolRuntime(
        {tool.name: True},
        healthy_dependencies={SPEC.dependency},
        abort_grace_s=abort_grace_s,
    )
    call = ToolCall(id="call-1", name=TOOL_NAME, arguments={})
    return runtime, snapshot, call


class HangingClient:
    """永远挂起的假 MCP 客户端：模拟远端无响应。"""

    def __init__(self) -> None:
        self.calls = 0

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        self.calls += 1
        await asyncio.Event().wait()


class InternalCancelClient:
    """调用时直接抛 anyio 内部取消：模拟 SDK task group 自己取消（远端断连）。"""

    def __init__(self) -> None:
        self.calls = 0

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        self.calls += 1
        raise asyncio.CancelledError("Cancelled via cancel scope 1bb96588360")


class PrefixedCancelOnCancelClient:
    """被 cancel 时故意抛带 anyio 前缀的 CancelledError（模拟 SDK 包装）。"""

    def __init__(self) -> None:
        self.calls = 0
        self.cancelled = asyncio.Event()

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        self.calls += 1
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled.set()
            raise asyncio.CancelledError(
                "Cancelled via cancel scope 1bb96588360"
            ) from None


# ---------------------------------------------------------------- 超时


def test_mcp_read_timeout_is_retried_with_same_args() -> None:
    """只读 MCP 工具超时：TIMEOUT/same_args，runtime 取消在飞调用并重试一次。"""
    client = HangingClient()
    runtime, snapshot, call = _runtime_with_tool(client, timeout_s=0.05)

    began = time.perf_counter()
    result = asyncio.run(runtime.invoke(snapshot, call, _context()))
    elapsed = time.perf_counter() - began

    assert result.is_error is True
    assert result.error is not None
    assert result.error.code == "TIMEOUT"
    assert result.error.retry_scope == "same_args"
    assert client.calls == 2
    assert elapsed < 1.0


def test_mcp_commit_timeout_is_never_replayed() -> None:
    """不可逆 MCP 工具超时：绝不重放，只调用一次。"""
    client = HangingClient()
    runtime, snapshot, call = _runtime_with_tool(
        client, effect="commit", timeout_s=0.05
    )

    result = asyncio.run(
        runtime.invoke(snapshot, call, _context(needs_credentials=True))
    )

    assert result.is_error is True
    assert result.error is not None
    assert result.error.code == "TIMEOUT"
    assert client.calls == 1


# ---------------------------------------------------------------- 取消归类


def test_mcp_client_internal_cancel_is_transport_error() -> None:
    """客户端自己抛 anyio 内部取消（远端断连）：仍归类为可重试的传输层故障。"""
    client = InternalCancelClient()
    runtime, snapshot, call = _runtime_with_tool(
        client, max_retries=0, timeout_s=1.0
    )

    result = asyncio.run(runtime.invoke(snapshot, call, _context()))

    assert result.is_error is True
    assert result.error is not None
    assert result.error.code == "MCP_TRANSPORT_ERROR"
    assert result.error.retry_scope == "same_args"
    assert client.calls == 1


def test_mcp_timeout_with_prefixed_cancel_is_still_timeout() -> None:
    """runtime 超时取消在飞 MCP 调用时，带 anyio 前缀的取消不能被当成链路故障。

    回归点：handler 若不先判外部取消，会把超时取消转成 MCP_TRANSPORT_ERROR，
    并可能被当成可重试故障。
    """
    client = PrefixedCancelOnCancelClient()
    runtime, snapshot, call = _runtime_with_tool(
        client, max_retries=0, timeout_s=0.05
    )

    result = asyncio.run(runtime.invoke(snapshot, call, _context()))

    assert result.is_error is True
    assert result.error is not None
    assert result.error.code == "TIMEOUT"
    assert client.calls == 1


def test_mcp_handler_propagates_external_cancel() -> None:
    """handler 任务被外部取消时原样上抛 CancelledError，不包成 ToolBusinessError。"""
    client = PrefixedCancelOnCancelClient()
    handler = make_mcp_handler(client, SPEC, "query-menu")
    context = _context()

    async def scenario() -> None:
        task = asyncio.ensure_future(handler({}, context))
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())

    assert client.calls == 1
    assert client.cancelled.is_set()


def test_abort_signal_interrupts_in_flight_mcp_call() -> None:
    """中止信号触发时，在飞的 MCP 调用被及时中断并返回 ABORTED。"""
    client = HangingClient()
    runtime, snapshot, call = _runtime_with_tool(client, timeout_s=30.0)
    controller = AbortController()

    async def scenario() -> tuple[Any, float]:
        task = asyncio.ensure_future(
            runtime.invoke(snapshot, call, _context(signal=controller.signal))
        )
        await asyncio.sleep(0.05)
        began = time.perf_counter()
        controller.abort("ctrl+c")
        result = await asyncio.wait_for(task, timeout=2.0)
        return result, time.perf_counter() - began

    result, elapsed = asyncio.run(scenario())

    assert result.is_error is True
    assert result.error is not None
    assert result.error.code == "ABORTED"
    assert result.error.retry_scope == "never"
    assert result.details == {"reason": "ctrl+c"}
    assert client.calls == 1
    assert elapsed < 1.0
