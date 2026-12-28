"""Agent 事件发射器：把同步事件安全地分发给订阅器。

约束：
- 所有事件都在事件循环线程内顺序发射；
- 订阅器抛异常只记日志，不让观测层把会话带崩；
- 构造时可带 trace_id：事件自身 trace_id 为空时自动补齐后再分发
  （功能点：事件级追踪关联，调用方无需逐条透传 trace_id）。

从 agent/loop.py 拆出，供主循环、模型调用阶段与工具分发共用。
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from .events import AgentEvent

logger = logging.getLogger(__name__)


class EventEmitter:
    """同步事件发射器：把事件顺序分发给 on_event 订阅器。"""

    __slots__ = ("_on_event", "_trace_id")

    def __init__(
        self,
        on_event: Callable[[AgentEvent], None] | None,
        trace_id: str = "",
    ) -> None:
        """初始化发射器。

        Args:
            on_event: 事件订阅器；None 时发射为空操作。
            trace_id: 会话追踪 ID；非空时自动补齐事件里缺失的 trace_id
                （功能点：事件流与 trace/audit 使用同一个追踪 ID）。
        """
        self._on_event = on_event
        self._trace_id = trace_id

    @property
    def trace_id(self) -> str:
        """当前发射器绑定的追踪 ID（可空串）。"""
        return self._trace_id

    def emit(self, event: AgentEvent) -> None:
        """发射一条事件；未订阅时是空操作。

        功能点：事件未自带 trace_id 且发射器绑定了 trace_id 时，用
        ``dataclasses.replace`` 补上后再分发（不修改原事件对象）。
        """
        if self._on_event is not None:
            if self._trace_id and not event.trace_id:
                event = replace(event, trace_id=self._trace_id)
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
