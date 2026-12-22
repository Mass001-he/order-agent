"""LLM 接入层：模型访问端口（Port）与提供商适配器。

全项目唯一的模型调用入口。Agent 层只依赖本层的 LLMProvider 协议，
不直接依赖任何厂商 SDK。
"""

from .contracts import (
    ChatResponse,
    LLMProvider,
    Message,
    TokenUsage,
    ToolCallRequest,
    normalize_tool_call_id,
    to_assistant_message,
)
from .errors import LLMError, LLMErrorKind
from .factory import create_llm
from .providers import OpenAICompatibleProvider

__all__ = [
    "ChatResponse",
    "LLMError",
    "LLMErrorKind",
    "LLMProvider",
    "Message",
    "OpenAICompatibleProvider",
    "TokenUsage",
    "ToolCallRequest",
    "create_llm",
    "normalize_tool_call_id",
    "to_assistant_message",
]