"""LLM 接入层：模型访问端口（Port）与提供商适配器。

全项目唯一的模型调用入口。Agent 层只依赖本层的 LLMProvider 协议，
不直接依赖任何厂商 SDK。

分层：

- ``contracts.py``：协议与数据契约（只回答"长什么样"）
- ``errors.py``：异常分类与"该不该重试"的判定口径
- ``policy.py``：重试与 token 配额的策略声明（只声明，不执行）
- ``quota.py``：会话级配额账本（记账与拦截）
- ``retry.py``：网关——**全项目唯一的 LLM 重试决策点**
- ``providers/``：各厂商适配器（只做协议翻译）

两种调用形态：

- ``complete()``：一次性拿完整结果；
- ``astream()``：流式拿增量文本 + 终态（重试边界在首块 delta 之前）。
"""

from .contracts import (
    ChatDelta,
    ChatResponse,
    ChatStreamEnd,
    LLMProvider,
    LLMStopReason,
    Message,
    StreamEvent,
    TokenUsage,
    ToolCallRequest,
    normalize_tool_call_id,
    to_assistant_message,
)
from .errors import (
    RETRYABLE_KINDS,
    LLMError,
    LLMErrorKind,
    LLMQuotaExceeded,
    LLMRetriesExhausted,
    retry_decision,
)
from .factory import build_quota, create_llm
from .policy import LLMRetryPolicy, LLMTokenPolicy
from .providers import OpenAICompatibleProvider
from .quota import LLMQuota
from .retry import RetryingProvider

__all__ = [
    "RETRYABLE_KINDS",
    "ChatDelta",
    "ChatResponse",
    "ChatStreamEnd",
    "LLMError",
    "LLMErrorKind",
    "LLMProvider",
    "LLMQuota",
    "LLMQuotaExceeded",
    "LLMRetriesExhausted",
    "LLMRetryPolicy",
    "LLMStopReason",
    "LLMTokenPolicy",
    "Message",
    "OpenAICompatibleProvider",
    "RetryingProvider",
    "StreamEvent",
    "TokenUsage",
    "ToolCallRequest",
    "build_quota",
    "create_llm",
    "normalize_tool_call_id",
    "retry_decision",
    "to_assistant_message",
]
