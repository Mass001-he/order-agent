"""LLM 接入层的异常定义。"""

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


class LLMError(RuntimeError):
    """LLM 调用失败。

    涵盖三类情况：网络/超时异常、HTTP 错误状态码、响应结构异常。
    provider 层负责把底层 httpx / SDK 异常统一转换成本异常抛给调用方，
    调用方无需感知底层的具体类型。

    Attributes:
        kind: 失败原因分类。
        retryable: 是否值得原样重试（换参数重试由调用方决定）。
    """

    def __init__(
        self,
        message: str,
        *,
        kind: LLMErrorKind = LLMErrorKind.UPSTREAM,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.retryable = retryable
