"""Agent 层：提示词、provider 适配与主循环。"""

from .loop import BASE_SYSTEM_PROMPT, SCENARIO_HINT, AgentLoop
from .prompts import SYSTEM_PROMPT
from .provider_adapter import parse_tool_calls, to_provider_tool_message

__all__ = [
    "BASE_SYSTEM_PROMPT",
    "SCENARIO_HINT",
    "SYSTEM_PROMPT",
    "AgentLoop",
    "parse_tool_calls",
    "to_provider_tool_message",
]