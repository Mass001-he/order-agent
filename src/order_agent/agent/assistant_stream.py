"""一轮 LLM 调用的 assistant 消息生命周期管理。

生命周期：message_start → message_update* → message_end（落盘）/
message_discarded（未落盘），只终结一次。从 agent/loop.py 拆出。
"""

from __future__ import annotations

from typing import Literal

from ..llm.contracts import ChatDelta, ChatResponse, Message
from .emitter import EventEmitter
from .events import MessageDiscarded, MessageEnd, MessageStart, MessageUpdate


class AssistantStream:
    """一轮 LLM 调用的 assistant 消息生命周期。

    生命周期只终结一次：正常/异常终态落定发 message_end，未写入历史
    （流式中止且无部分文本、LLM 调用失败）发 message_discarded。
    """

    __slots__ = ("_emitter", "_text", "_closed")

    def __init__(self, emitter: EventEmitter) -> None:
        self._emitter = emitter
        self._text = ""
        self._closed = False

    @property
    def text(self) -> str:
        """已收到的增量文本（用于中止时保留部分结果）。"""
        return self._text

    def start(self) -> None:
        """流式调用开始：发 assistant 占位消息的 message_start。"""
        self._emitter.emit(
            MessageStart(message={"role": "assistant", "content": ""})
        )

    def update(self, delta: ChatDelta) -> None:
        """收到一段增量文本：累积并发射 message_update。"""
        if self._closed:
            return
        self._text += delta.content
        self._emitter.emit(
            MessageUpdate(
                message={"role": "assistant", "content": self._text},
                assistant_message_event=delta,
            )
        )

    def end(self, message: Message, response: ChatResponse | None = None) -> None:
        """assistant 消息落定（写入历史或作为终态保留）：发射 message_end。"""
        if not self._mark_closed():
            return
        self._emitter.emit(MessageEnd(message=dict(message), response=response))

    def discard(self, reason: Literal["llm_error", "aborted", "no_content"]) -> None:
        """assistant 消息未写入历史：发射 message_discarded。"""
        if not self._mark_closed():
            return
        self._emitter.emit(
            MessageDiscarded(
                message={"role": "assistant", "content": self._text},
                reason=reason,
            )
        )

    def _mark_closed(self) -> bool:
        """标记收束状态：只允许第一次收束生效，避免重复事件。"""
        if self._closed:
            return False
        self._closed = True
        return True
