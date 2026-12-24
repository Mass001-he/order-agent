"""LLM provider 工厂。"""

from __future__ import annotations

from ..config import Settings
from .contracts import LLMProvider
from .policy import LLMRetryPolicy, LLMTokenPolicy
from .providers import OpenAICompatibleProvider
from .quota import LLMQuota
from .retry import RetryingProvider


def build_quota(settings: Settings) -> LLMQuota:
    """按配置构造会话级配额账本。

    Args:
        settings: 应用配置。

    Returns:
        配额账本。
    """
    return LLMQuota(
        retry_policy=LLMRetryPolicy(
            max_retries=settings.llm_max_retries,
            retry_budget=settings.llm_retry_budget,
            backoff_s=settings.llm_retry_backoff_s,
            deadline_s=settings.llm_retry_deadline_s,
            timeout_s=settings.llm_timeout_s,
        ),
        token_policy=LLMTokenPolicy(
            max_tokens=settings.llm_max_tokens,
            context_tokens=settings.llm_context_tokens,
            turn_tokens=settings.llm_turn_tokens,
            session_tokens=settings.llm_session_tokens,
        ),
    )


def create_llm(
    settings: Settings,
    quota: LLMQuota | None = None,
) -> LLMProvider:
    """按配置创建对应的 LLM provider。

    返回的是网关（:class:`~order_agent.llm.retry.RetryingProvider`）：
    重试与配额拦截都在网关里，调用方拿到的仍是标准的
    :class:`~order_agent.llm.contracts.LLMProvider` 协议。
    网关对 ``complete()`` 与 ``astream()`` 一视同仁：重试、配额拦截与
    记账在两条路径上同口径透传。

    约束：本函数只读取传入的 settings 对象，不直接访问 os.environ，
    也不硬编码任何 API key。

    Args:
        settings: 应用配置。
        quota: 会话级配额账本；为 None 时按配置新建一份。

    Returns:
        带重试与配额拦截的 provider。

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

    active_quota = quota if quota is not None else build_quota(settings)

    # deepseek / openai / qwen / ollama 均为 OpenAI 兼容协议
    base = OpenAICompatibleProvider(
        base_url,
        api_key,
        model,
        timeout=active_quota.retry_policy.timeout_s,
    )
    return RetryingProvider(base, active_quota)
