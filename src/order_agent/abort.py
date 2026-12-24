"""协作式中止原语：AbortController / AbortSignal 与有界清理。

对齐 pi agent（Web AbortController + AbortSignal）语义：

- ``AbortController`` 是唯一的发射端：``abort(reason)`` 线程安全、幂等、首因生效；
- ``AbortSignal`` 是只读视图：``aborted``（同步布尔，任何线程立即可见）、
  ``reason``、``wait()``（协程等待，已中止立即返回）、``throw_if_aborted()``
  （供 handler 在检查点协作退出）；
- handler 只拿到只读 signal，在检查点判断 ``if signal.aborted:`` 提前退出。

为什么 ``aborted`` 用 ``threading.Event`` 做底座：
中止可能来自其他线程（Ctrl+C 信号处理器 / UI 取消按钮），而 ``asyncio.Event``
只能被事件循环线程安全地置位；当事件循环被同步 handler 占住时，
``call_soon_threadsafe`` 投递的回调排不上队，取消会一直延迟到 handler 返回。
``threading.Event`` 让 ``aborted`` 在任何代码路径同步可见；asyncio 侧通过
``wait()`` 注册的 Future + ``call_soon_threadsafe`` 唤醒。

中止是协作式的：调用方只负责发信号（``controller.abort()``）并等待 handler
在宽限期（grace）内自行收尾。handler 可以：

- 在检查点判断 ``signal.aborted`` / 调用 ``signal.throw_if_aborted()``，提前退出；
- 什么都不做（吞掉 ``CancelledError`` 或长时间阻塞），此时宽限期一到，
  runtime 不再等待该 handler，直接返回 ABORTED / TIMEOUT。

约束：只依赖标准库，不 import runtime 其它模块（contracts 反向依赖本模块）。
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any

# 中止/超时后等待 handler 清理的宽限期（秒）
ABORT_GRACE_S = 1.0


class AbortSignal:
    """只读中止信号：``aborted`` 是同步布尔，``wait()`` 可跨协程/线程等待。

    不由调用方直接构造，一律通过 ``AbortController.signal`` 获取。
    """

    def __init__(self, controller: "AbortController") -> None:
        """初始化信号（仅由 AbortController 调用）。

        Args:
            controller: 持有状态的所有者。
        """
        self._controller = controller

    @property
    def aborted(self) -> bool:
        """是否已中止（同步布尔，任意线程立即可见）。"""
        return self._controller._is_aborted()

    @property
    def reason(self) -> str | None:
        """中止原因（首个触发者的原因，后续触发不覆盖）；未中止时为 None。"""
        return self._controller._current_reason()

    async def wait(self) -> None:
        """挂起直到中止触发；已中止时立即返回。

        可在多个协程里同时等待；等待中的任务被取消时会自动注销。
        """
        loop = asyncio.get_running_loop()
        waiter: asyncio.Future[None] = loop.create_future()
        self._controller._register(loop, waiter)
        try:
            await waiter
        finally:
            self._controller._unregister(waiter)

    def throw_if_aborted(self) -> None:
        """已中止时抛 ``asyncio.CancelledError``（供 handler 协作退出）。"""
        if self.aborted:
            raise asyncio.CancelledError(f"aborted: {self.reason}")


class AbortController:
    """中止信号的发射端：``abort()`` 幂等、首因生效、线程安全。"""

    def __init__(self, reason: str = "user") -> None:
        """初始化控制器。

        Args:
            reason: ``abort()`` 未显式传原因时使用的默认原因。
        """
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._reason: str | None = None
        self._default_reason = reason
        self._waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]] = []
        self._signal = AbortSignal(self)

    @property
    def signal(self) -> AbortSignal:
        """只读信号视图（交给 handler / runtime / provider）。"""
        return self._signal

    def abort(self, reason: str | None = None) -> bool:
        """触发中止；已中止时不覆盖原因。

        可在任意线程调用（信号处理器 / UI 取消按钮 / 事件循环线程）。

        Args:
            reason: 中止原因；为 None 时用构造时的默认原因。

        Returns:
            True 表示本次调用首次触发了中止；已中止时返回 False。
        """
        with self._lock:
            if self._event.is_set():
                return False
            self._reason = reason if reason is not None else self._default_reason
            self._event.set()
            waiters, self._waiters = self._waiters, []
        for loop, waiter in waiters:
            try:
                # wait() 里的 Future 只属于事件循环线程，唤醒必须投递回该循环
                loop.call_soon_threadsafe(_resolve_waiter, waiter)
            except RuntimeError:
                # 事件循环已关闭：没人等了，忽略
                pass
        return True

    # ------------------------------------------------------ AbortSignal 内部

    def _is_aborted(self) -> bool:
        """供 AbortSignal.aborted 读取。"""
        return self._event.is_set()

    def _current_reason(self) -> str | None:
        """供 AbortSignal.reason 读取。"""
        return self._reason

    def _register(
        self,
        loop: asyncio.AbstractEventLoop,
        waiter: asyncio.Future[None],
    ) -> None:
        """登记一个等待者；已中止时立即唤醒（在事件循环线程中调用）。"""
        with self._lock:
            if self._event.is_set():
                if not waiter.done():
                    waiter.set_result(None)
                return
            self._waiters.append((loop, waiter))

    def _unregister(self, waiter: asyncio.Future[None]) -> None:
        """注销等待者（wait() 结束/被取消时调用）。"""
        with self._lock:
            self._waiters = [
                (loop, item)
                for loop, item in self._waiters
                if item is not waiter
            ]


def _resolve_waiter(waiter: asyncio.Future[None]) -> None:
    """在事件循环线程里唤醒单个等待者；已完成/已取消的跳过。"""
    if not waiter.done():
        waiter.set_result(None)


def _consume_task_result(task: asyncio.Task[Any]) -> None:
    """取走已完成任务的异常，避免 "Task exception was never retrieved" 告警。"""
    if task.cancelled():
        return
    try:
        task.exception()
    except asyncio.CancelledError:  # pragma: no cover - 防御式兜底
        pass


async def abort_task_and_wait(
    task: asyncio.Task[Any],
    grace_s: float = ABORT_GRACE_S,
) -> bool:
    """中止任务并在宽限期内等待它收尾；不配合的任务不再等待。

    Args:
        task: 要中止的任务（handler 或 LLM 调用）。
        grace_s: 等待收尾的最长时间（秒）。

    Returns:
        True 表示任务在宽限期内结束（异常已回收）；
        False 表示宽限期到了任务仍未结束（已挂 done callback 兜底消费结果）。
    """
    if task.done():
        _consume_task_result(task)
        return True
    task.cancel()
    if grace_s > 0:
        done, _pending = await asyncio.wait({task}, timeout=grace_s)
        if task in done:
            _consume_task_result(task)
            return True
    task.add_done_callback(_consume_task_result)
    return False
