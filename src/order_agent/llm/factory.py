"""LLM provider 工厂。"""

from __future__ import annotations

from ..config import Settings
from .contracts import LLMProvider
from .providers import OpenAICompatibleProvider


def create_llm(settings: Settings) -> LLMProvider:
    """按配置创建对应的 LLM provider。

    约束：本函数只读取传入的 settings 对象，不直接访问 os.environ，
    也不硬编码任何 API key。

    Args:
        settings: 应用配置。

    Returns:
        与 ``settings.llm_provider`` 匹配的 provider 实例。

    Raises:
        ConfigurationError: provider 合法但未配置对应的 api_key。
        ValueError: provider 未知。
        NotImplementedError: provider 暂未实现。
    """
    api_key, base_url, model = settings.resolve_llm()
    provider = settings.provider

    if provider == "anthropic":
        # TODO: 待实现，需单独适配 messages 格式
        # Anthropic 走 /v1/messages，消息体为 {"model", "system", "messages"}，
        # 且没有 OpenAI 的 temperature/max_tokens 同义字段，需要单独实现。
        raise NotImplementedError(
            "anthropic provider 待实现，需单独适配 messages 格式"
        )

    # deepseek / openai / qwen / ollama 均为 OpenAI 兼容协议
    return OpenAICompatibleProvider(base_url, api_key, model)