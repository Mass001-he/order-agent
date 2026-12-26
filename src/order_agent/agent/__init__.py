"""Agent 层：提示词、工具调用适配、事件契约与主循环。"""

from .contracts import TurnResult, TurnStopReason
from .events import (
    AgentEnd,
    AgentEvent,
    AgentStart,
    ApprovalRequested,
    ApprovalResolved,
    MessageDiscarded,
    MessageEnd,
    MessageStart,
    MessageUpdate,
    ToolCallInvalid,
    ToolExecutionEnd,
    ToolExecutionStart,
    ToolExecutionUpdate,
    TurnEnd,
    TurnStart,
)
from .loop import BASE_SYSTEM_PROMPT, SCENARIO_HINT, AgentLoop
from .prompts import SYSTEM_PROMPT
from .tool_call_adapter import parse_tool_calls, to_provider_tool_message

__all__ = [
    "BASE_SYSTEM_PROMPT",
    "SCENARIO_HINT",
    "SYSTEM_PROMPT",
    "AgentEvent",
    "AgentLoop",
    "AgentStart",
    "AgentEnd",
    "ApprovalRequested",
    "ApprovalResolved",
    "MessageDiscarded",
    "MessageEnd",
    "MessageStart",
    "MessageUpdate",
    "ToolCallInvalid",
    "ToolExecutionEnd",
    "ToolExecutionStart",
    "ToolExecutionUpdate",
    "TurnEnd",
    "TurnResult",
    "TurnStart",
    "TurnStopReason",
    "parse_tool_calls",
    "to_provider_tool_message",
]