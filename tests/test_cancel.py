"""主动中止的测试：AbortSignal、runtime 中止竞速与有界宽限期。

覆盖点：
1. AbortController 单向、幂等、首因生效；AbortSignal.aborted 跨线程同步可见；
2. 预中止直接短路，不调用 handler，也不消费审批凭证；
3. 在飞 handler 被及时中止（不等它自然结束）；
4. 协作式 handler 可通过 context.signal 感知中止（wait / aborted / throw_if_aborted）；
5. 不配合（吞掉 CancelledError）的 handler 不会拖住调用方；
6. 退避等待期间中止同样立即生效；
7. 外部 task.cancel() 仍然原样传播 CancelledError；
8. 超时不会被吞取消的 handler 拖死。
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Mapping
from typing import Any

import pytest

from order_agent.abort import (
    ABORT_GRACE_S,
    AbortController,
    AbortSignal,
    abort_task_and_wait,
)
from order_agent.runtime.contracts import (
    ExecutionContext,
    McpToolOutput,
    StrictModel,
    ToolBusinessError,
    ToolCall,
)
from order_agent.runtime.executor import ToolRuntime
from order_agent.runtime.policy import ToolPolicy
from order_agent.runtime.registry import ToolDefinition, ToolRegistry


class EmptyArgs(StrictModel):
    """无入参工具的入参模型。"""


def _tool(handler: Any, **policy_overrides: Any) -> ToolDefinition:
    """构造一个用于中止测试的工具。"""
    policy_kwargs: dict[str, Any] = {
        "effect": "read",
        "risk": "low",
        "permission": "demo:read",
        "timeout_s": 5.0,
        "max_retries": 0,
        "retry_backoff_s": 0.0,
    }
    policy_kwargs.update(policy_overrides)
    return ToolDefinition(
        name="demo",
        version="1.0.0",
        description="测试用工具",
        input_model=EmptyArgs,
        output_model=McpToolOutput,
        handler=handler,
        policy=ToolPolicy(**policy_kwargs),
    )


def _setup(
    tool: ToolDefinition,
    *,
    abort_grace_s: float = ABORT_GRACE_S,
) -> tuple[ToolRuntime, Any]:
    """注册工具并返回 (runtime, snapshot)。"""
    registry = ToolRegistry()
    registry.register(tool)
    snapshot = registry.snapshot({tool.name: tool.version}, {tool.name: True})
    runtime = ToolRuntime(
        {tool.name: True},
        healthy_dependencies=set(),
        abort_grace_s=abort_grace_s,
    )
    return runtime, snapshot


def _context(signal: AbortSignal | None = None) -> ExecutionContext:
    return ExecutionContext(
        user_id="u-1",
        tenant_id="t-1",
        permissions=frozenset({"demo:read"}),
        signal=signal,
    )


def _call() -> ToolCall:
    return ToolCall(id="call-1", name="demo", arguments={})


# ---------------------------------------------------------------- 中止原语


def test_controller_abort_is_one_way_and_idempotent() -> None:
    """中止单向生效：首次触发记录原因，重复触发不覆盖。"""
    controller = AbortController(reason="user")
    signal = controller.signal

    assert signal.aborted is False
    assert signal.reason is None
    assert controller.abort("ctrl+c") is True
    assert signal.aborted is True
    assert signal.reason == "ctrl+c"
    assert controller.abort("other") is False
    assert signal.reason == "ctrl+c"


def test_abort_without_reason_uses_default() -> None:
    """abort() 不传原因时使用构造时的默认原因。"""
    controller = AbortController(reason="ui")
    assert controller.abort() is True
    assert controller.signal.reason == "ui"


def test_signal_aborted_is_visible_across_threads() -> None:
    """从其他线程 abort：aborted 同步可见，不依赖事件循环调度。"""
    controller = AbortController()

    def worker() -> None:
        controller.abort("ctrl+c")

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join(timeout=2.0)

    assert controller.signal.aborted is True
    assert controller.signal.reason == "ctrl+c"


def test_signal_wait_wakes_multiple_waiters() -> None:
    """wait() 在 abort 时唤醒所有等待者；throw_if_aborted 抛 CancelledError。"""
    controller = AbortController("user")
    signal = controller.signal

    async def scenario() -> None:
        waiters = [asyncio.ensure_future(signal.wait()) for _ in range(3)]
        await asyncio.sleep(0)
        controller.abort("ctrl+c")
        await asyncio.wait_for(asyncio.gather(*waiters), timeout=1.0)
        with pytest.raises(asyncio.CancelledError, match="aborted"):
            signal.throw_if_aborted()

    asyncio.run(scenario())


def test_signal_wait_returns_immediately_when_already_aborted() -> None:
    """已中止时 wait() 立即返回，不挂起。"""
    controller = AbortController("user")
    controller.abort("user")

    async def scenario() -> None:
        await asyncio.wait_for(controller.signal.wait(), timeout=1.0)

    asyncio.run(scenario())


# ---------------------------------------------------------------- 预中止


class _ExplodingStore:
    """任何凭证消费都算失败：预中止必须在消费之前短路。"""

    def consume(self, **kwargs: Any) -> Any:
        raise AssertionError("预中止的调用不能消费审批凭证")


def test_pre_aborted_call_skips_handler_and_credentials() -> None:
    """调用前已中止：直接返回 ABORTED，不执行 handler，也不消费审批凭证。"""
    calls: list[int] = []

    async def handler(params: Mapping[str, Any], context: ExecutionContext) -> Any:
        calls.append(1)
        return {"ok": True}

    tool = _tool(
        handler,
        effect="write",
        risk="high",
        requires_approval=True,
        requires_confirmation=True,
    )
    registry = ToolRegistry()
    registry.register(tool)
    snapshot = registry.snapshot({tool.name: tool.version}, {tool.name: True})
    runtime = ToolRuntime(
        {tool.name: True},
        healthy_dependencies=set(),
        approval_store=_ExplodingStore(),
    )
    controller = AbortController()
    controller.abort("user")

    result = asyncio.run(
        runtime.invoke(snapshot, _call(), _context(controller.signal))
    )

    assert result.is_error is True
    assert result.error is not None
    assert result.error.code == "ABORTED"
    assert result.error.retry_scope == "never"
    assert result.details == {"reason": "user"}
    payload = json.loads(result.content)
    assert payload["code"] == "ABORTED"
    assert payload["retry_scope"] == "never"
    assert calls == []


# ---------------------------------------------------------------- 在飞中止


def test_abort_interrupts_in_flight_handler() -> None:
    """调用进行中触发中止：handler 被取消，runtime 及时返回 ABORTED。"""
    started = asyncio.Event()

    async def slow(params: Mapping[str, Any], context: ExecutionContext) -> Any:
        started.set()
        await asyncio.Event().wait()
        return {"ok": True}

    tool = _tool(slow, timeout_s=30.0)
    runtime, snapshot = _setup(tool)
    controller = AbortController()

    async def scenario() -> tuple[Any, float]:
        invoke_task = asyncio.ensure_future(
            runtime.invoke(snapshot, _call(), _context(controller.signal))
        )
        await asyncio.wait_for(started.wait(), timeout=1.0)
        began = time.perf_counter()
        controller.abort("user")
        result = await asyncio.wait_for(invoke_task, timeout=2.0)
        return result, time.perf_counter() - began

    result, elapsed = asyncio.run(scenario())

    assert result.is_error is True
    assert result.error is not None
    assert result.error.code == "ABORTED"
    assert result.details == {"reason": "user"}
    assert elapsed < 1.0


def test_cooperative_handler_can_wait_on_abort_signal() -> None:
    """handler 可以协作式等待 context.signal，主动感知中止并及时退出。"""
    started = asyncio.Event()
    saw_abort = asyncio.Event()

    async def cooperative(
        params: Mapping[str, Any],
        context: ExecutionContext,
    ) -> Any:
        assert context.signal is not None
        started.set()
        await context.signal.wait()
        saw_abort.set()
        context.signal.throw_if_aborted()

    tool = _tool(cooperative, timeout_s=30.0)
    runtime, snapshot = _setup(tool)
    controller = AbortController()

    async def scenario() -> Any:
        task = asyncio.ensure_future(
            runtime.invoke(snapshot, _call(), _context(controller.signal))
        )
        await asyncio.wait_for(started.wait(), timeout=1.0)
        controller.abort("ctrl+c")
        return await asyncio.wait_for(task, timeout=2.0)

    result = asyncio.run(scenario())

    assert saw_abort.is_set()
    assert result.error is not None
    assert result.error.code == "ABORTED"
    assert result.details == {"reason": "ctrl+c"}


def test_stubborn_handler_does_not_block_abort() -> None:
    """handler 吞掉 CancelledError 时，宽限期一到 runtime 照样返回 ABORTED。"""
    release = asyncio.Event()

    async def stubborn(params: Mapping[str, Any], context: ExecutionContext) -> Any:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await release.wait()
        return {"ok": True}

    tool = _tool(stubborn, timeout_s=30.0)
    runtime, snapshot = _setup(tool, abort_grace_s=0.05)
    controller = AbortController()

    async def scenario() -> tuple[Any, float]:
        task = asyncio.ensure_future(
            runtime.invoke(snapshot, _call(), _context(controller.signal))
        )
        await asyncio.sleep(0.02)
        began = time.perf_counter()
        controller.abort("user")
        result = await asyncio.wait_for(task, timeout=2.0)
        elapsed = time.perf_counter() - began
        # 释放不配合的 handler，避免 asyncio.run 收尾时挂住
        release.set()
        await asyncio.sleep(0.05)
        return result, elapsed

    result, elapsed = asyncio.run(scenario())

    assert result.error is not None
    assert result.error.code == "ABORTED"
    # 最多等 0.05s 宽限期，绝不等 handler 执行完成
    assert elapsed < 0.5


def test_timeout_is_not_defeated_by_swallowing_handler() -> None:
    """超时取消被 handler 吞掉时，宽限期过后仍返回 TIMEOUT。"""
    release = asyncio.Event()

    async def stubborn(params: Mapping[str, Any], context: ExecutionContext) -> Any:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await release.wait()
        return {"ok": True}

    tool = _tool(stubborn, timeout_s=0.05)
    runtime, snapshot = _setup(tool, abort_grace_s=0.05)

    async def scenario() -> tuple[Any, float]:
        began = time.perf_counter()
        result = await asyncio.wait_for(
            runtime.invoke(snapshot, _call(), _context()), timeout=2.0
        )
        elapsed = time.perf_counter() - began
        release.set()
        await asyncio.sleep(0.05)
        return result, elapsed

    result, elapsed = asyncio.run(scenario())

    assert result.error is not None
    assert result.error.code == "TIMEOUT"
    assert elapsed < 0.5


# ---------------------------------------------------------------- 退避与外部取消


def test_abort_during_retry_backoff_stops_immediately() -> None:
    """退避等待期间中止：不再发起下一次尝试，立即返回 ABORTED。"""
    calls = 0
    controller = AbortController()

    async def failing(params: Mapping[str, Any], context: ExecutionContext) -> Any:
        nonlocal calls
        calls += 1
        # 第一次尝试失败后，在退避窗口内触发中止
        loop = asyncio.get_running_loop()
        loop.call_later(0.02, controller.abort, "user")
        raise ToolBusinessError(
            "MCP_TRANSPORT_ERROR", "链路抖动", retry_scope="same_args"
        )

    tool = _tool(failing, max_retries=2, retry_backoff_s=5.0)
    runtime, snapshot = _setup(tool)

    began = time.perf_counter()
    result = asyncio.run(
        runtime.invoke(snapshot, _call(), _context(controller.signal))
    )
    elapsed = time.perf_counter() - began

    assert result.is_error is True
    assert result.error is not None
    assert result.error.code == "ABORTED"
    assert calls == 1
    assert elapsed < 1.0


def test_outer_task_cancel_still_propagates() -> None:
    """外部直接 cancel 任务：CancelledError 原样上抛，handler 同样被取消。"""
    started = asyncio.Event()
    handler_cancelled = asyncio.Event()

    async def slow(params: Mapping[str, Any], context: ExecutionContext) -> Any:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            handler_cancelled.set()
            raise
        return {"ok": True}

    tool = _tool(slow, timeout_s=30.0)
    runtime, snapshot = _setup(tool)

    async def scenario() -> None:
        task = asyncio.ensure_future(
            runtime.invoke(snapshot, _call(), _context())
        )
        await asyncio.wait_for(started.wait(), timeout=1.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())

    assert handler_cancelled.is_set()


def test_abort_task_and_wait_handles_done_task() -> None:
    """已完成的任务直接消费异常，不会重新取消。"""

    async def scenario() -> bool:
        async def boom() -> None:
            raise RuntimeError("boom")

        task = asyncio.ensure_future(boom())
        await asyncio.sleep(0)
        return await abort_task_and_wait(task, grace_s=0.1)

    assert asyncio.run(scenario()) is True


def test_runtime_rejects_non_positive_abort_grace() -> None:
    """宽限期必须为正数。"""
    with pytest.raises(ValueError, match="abort_grace_s"):
        ToolRuntime({}, healthy_dependencies=set(), abort_grace_s=0)
