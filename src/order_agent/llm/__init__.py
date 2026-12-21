"""LLM 接入层：provider 抽象、OpenAI 兼容实现与工厂。"""

from .errors import LLMError
from .factory import create_llm
from .provider import ChatResponse, LLMProvider, OpenAICompatibleProvider

__all__ = [
    "ChatResponse",
    "LLMError",
    "LLMProvider",
    "OpenAICompatibleProvider",
    "create_llm",
]
