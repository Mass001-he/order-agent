"""Agent 层结果契约：一轮 run() 的结果与结束原因。

本模块只回答"长什么样"，不含执行逻辑；放在独立模块里，
让事件定义（agent/events.py）与主循环（agent/loop.py）都能引用而不产生循环依赖。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

# 一轮对话的结束原因（对齐 pi 的 stopReason 命名）：
# - stop：正常得到模型最终回复（或模型没有回复文本的完成态）；
# - length：模型输出达到 max_tokens 被截断（非正常完成）；
# - error：上游异常结束（如 content_filter / 流中断，非正常完成）；
# - aborted：外部 abort() 中止，可能带部分结果；
# - max_rounds：耗尽最大轮次仍未得到最终回复。
TurnStopReason = Literal["stop", "length", "error", "aborted", "max_rounds"]


@dataclass(frozen=True)
class TurnResult:
    """一轮 run() 的结果。

    Attributes:
        text: 模型最终文本；中止/非正常结束时尽可能保留已产生的部分文本，无则空串。
        stop_reason: 本轮结束原因（stop / length / error / aborted / max_rounds）。
        abort_reason: 中止原因（如 ``"ctrl+c"`` / ``"user"``）；未中止时为 None。
    """

    text: str
    stop_reason: TurnStopReason = "stop"
    abort_reason: str | None = None
