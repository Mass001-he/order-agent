"""LLM 接入层的异常定义。

本模块只回答"错成什么样、该不该重试"，不含任何重试动作——
重试的执行在 :mod:`order_agent.llm.retry`（网关层）。
"""

from __future__ import annotations

from enum import Enum


class LLMErrorKind(str, Enum):
    """LLM 调用失败的原因分类。

    与 mcp/errors.py 的四层分类同一套思路：调用方据此决定
    该不该原样重试、该不该换参数、该不该直接放弃。
    """

    AUTH = "AUTH_FAILED"
    """凭证无效或无权限（401 / 403）。"""

    RATE_LIMIT = "RATE_LIMITED"
    """被限流（429）。"""

    TIMEOUT = "TIMEOUT"
    """请求超时。"""

    BAD_REQUEST = "BAD_REQUEST"
    """请求本身有问题（其他 4xx）。"""

    UPSTREAM = "UPSTREAM_ERROR"
    """上游服务报错（5xx）。"""

    BAD_RESPONSE = "BAD_RESPONSE"
    """响应不是合法 JSON，或结构对不上。"""

    NETWORK = "NETWORK_ERROR"
    """连接不上上游。"""

    BACKEND = "BACKEND_UNAVAILABLE"
    """后端本身不可用（如依赖未安装）。"""

    QUOTA = "QUOTA_EXCEEDED"
    """本地配额超限（token 上限、重试预算或墙钟时长）。"""


# 默认可重试的 kind：瞬态技术故障，重试有意义
#
# AUTH / BAD_REQUEST / BAD_RESPONSE / BACKEND / QUOTA 都不在其中：
# 凭证不会自愈、请求本身有问题、同参重发大概率同样失败。
RETRYABLE_KINDS: frozenset[LLMErrorKind] = frozenset(
    {
        LLMErrorKind.RATE_LIMIT,
        LLMErrorKind.TIMEOUT,
        LLMErrorKind.UPSTREAM,
        LLMErrorKind.NETWORK,
    }
)


class LLMError(RuntimeError):
    """LLM 调用失败。

    涵盖三类情况：网络/超时异常、HTTP 错误状态码、响应结构异常。
    provider 层负责把底层 httpx / SDK 异常统一转换成本异常抛给调用方，
    调用方无需感知底层的具体类型。

    Attributes:
        kind: 失败原因分类。
        retryable: 是否值得原样重试（换参数重试由调用方决定）。
        retry_after_s: 服务端建议的等待秒数（如 429 的 Retry-After）；
            为 None 表示服务端没给建议。
    """

    def __init__(
        self,
        message: str,
        *,
        kind: LLMErrorKind = LLMErrorKind.UPSTREAM,
        retryable: bool = False,
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.retryable = retryable
        self.retry_after_s = retry_after_s


class LLMRetriesExhausted(LLMError):
    """重试次数、时长或预算耗尽后仍然失败。

    与原始 :class:`LLMError` 分开，是为了让调用方能区分
    "一次都没试过"和"试过了还是不行"。

    Attributes:
        attempts: 总共尝试了几次（含首次）。
        cause: 最后一次失败的原始异常。
    """

    def __init__(
        self,
        message: str,
        *,
        kind: LLMErrorKind = LLMErrorKind.UPSTREAM,
        attempts: int = 0,
        cause: BaseException | None = None,
    ) -> None:
        super().__init__(message, kind=kind, retryable=False)
        self.attempts = attempts
        self.cause = cause


class LLMQuotaExceeded(LLMError):
    """配额超限：token 上限、重试预算或墙钟时长。

    这是本地护栏主动拒绝请求，不是上游返回的错误。

    Attributes:
        scope: 超限的额度名（``context`` / ``turn`` / ``session`` / ``retry_budget``）。
        limit: 额度上限。
        used: 已用量（或本次请求的预估值）。
    """

    def __init__(
        self,
        message: str,
        *,
        scope: str,
        limit: int,
        used: int,
    ) -> None:
        super().__init__(message, kind=LLMErrorKind.QUOTA, retryable=False)
        self.scope = scope
        self.limit = limit
        self.used = used


def retry_decision(
    exc: LLMError,
    retryable_kinds: frozenset[LLMErrorKind] = RETRYABLE_KINDS,
) -> bool:
    """判断这个失败该不该原样重试。

    两道闸门都要过：

    1. **分类层**：``exc.retryable`` 为真，即分类器认定它是瞬态故障；
    2. **策略层**：``exc.kind`` 在策略许可的集合里。

    少任何一道都可能让"永远不会成功"的调用反复重试，
    所以分类层与策略层各自独立判断，谁也不替谁做主。

    Args:
        exc: 待判断的异常。
        retryable_kinds: 策略许可重试的 kind 集合。

    Returns:
        True 表示可以原样重试。
    """
    return exc.retryable and exc.kind in retryable_kinds
