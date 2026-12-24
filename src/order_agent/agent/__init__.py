"""Agent 层：提示词、工具调用适配与主循环。"""

from .loop import BASE_SYSTEM_PROMPT, SCENARIO_HINT, AgentLoop, TurnResult, TurnStopReason
from .prompts import SYSTEM_PROMPT
from .tool_call_adapter import parse_tool_calls, to_provider_tool_message

__all__ = [
    "BASE_SYSTEM_PROMPT",
    "SCENARIO_HINT",
    "SYSTEM_PROMPT",
    "AgentLoop",
    "TurnResult",
    "TurnStopReason",
    "parse_tool_calls",
    "to_provider_tool_message",
]