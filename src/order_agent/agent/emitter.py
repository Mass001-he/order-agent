"""Agent 事件发射器：把同步事件安全地分发给订阅器。

约束：
- 所有事件都在事件循环线程内顺序发射；
- 订阅器抛异常只记日志，不让观测层把会话带崩。

从 agent/loop.py 拆出，供主循环、模型调用阶段与工具分发共用。
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from .events import AgentEvent

logger = logging.getLogger(__name__)


class EventEmitter:
    """同步事件发射器：把事件顺序分发给 on_event 订阅器。"""

    __slots__ = ("_on_event",)

    def __init__(self, on_event: Callable[[AgentEvent], None] | None) -> None:
        self._on_event = on_event

    def emit(self, event: AgentEvent) -> None:
        """发射一条事件；未订阅时是空操作。"""
        if self._on_event is not None:
            self._safe_call(self._on_event, event)

    @staticmethod
    def _safe_call(callback: Callable[..., None], *args: Any) -> None:
        """调用订阅器；异常只记日志，不影响主循环。"""
        try:
            callback(*args)
        except Exception:
            logger.exception(
                "agent event listener failed: %s",
                getattr(callback, "__qualname__", repr(callback)),
            )
