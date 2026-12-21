"""MCP 错误分层：把远端故障按性质分成四类。

四层与判据：

- **transport**：故障在链路上（连接、超时、SSE 中断、HTTP 状态码），
  同参重试可能成功；
- **protocol**：故障在协议交互上（响应结构不合约、schema 非法、
  JSON-RPC 协议错误），重试无意义；
- **tool**：故障在工具实现上（远端工具自己报错）；
- **business**：故障在业务规则上（缺货、门店打烊）。

异常分类集中在本模块，handler 不再自己判断异常类型——
否则会把"协议错误"误判成"传输错误"，让永远不会成功的调用反复重试。

约束：本模块只做分类，不依赖 runtime 层以外的任何东西。
"""

from __future__ import annotations

import asyncio
import logging

import httpx2
from mcp.client.streamable_http import StreamableHTTPError
from mcp.shared.exceptions import MCPError
from mcp_types import INTERNAL_ERROR

from ..runtime.contracts import RetryScope

logger = logging.getLogger(__name__)

# anyio 内部取消的固定前缀（MCP SDK 的 task group 自己取消时用）
_ANYIO_CANCEL_PREFIX = "Cancelled via cancel scope "

# 鉴权失败：重试没有意义（token 不会自己变好）
_AUTH_STATUS = frozenset({401, 403})

# 限流：属于"稍后"语义，不该立即同参重试
_RATE_LIMIT_STATUS = 429


def is_internal_cancellation(exc: BaseException) -> bool:
    """判断是不是 anyio 内部取消，而不是外层要停掉整个进程。

    MCP SDK 内部用 task group 跑传输层，远端断连时它会先取消自己的 scope，
    表现出来就是一个 CancelledError（它是 BaseException 的子类，
    ``except Exception`` 抓不到）。这种取消只说明"这个 Server 挂了"；
    而用户按 Ctrl+C 引起的外层取消必须原样往上抛。

    Args:
        exc: 待判断的异常。

    Returns:
        True 表示这是 anyio 内部取消。
    """
    current: BaseException = exc
    while True:
        if (
            current.args
            and isinstance(current.args[0], str)
            and current.args[0].startswith(_ANYIO_CANCEL_PREFIX)
        ):
            return True
        if isinstance(current.__context__, asyncio.CancelledError):
            current = current.__context__
            continue
        return False


def _http_status(exc: BaseException) -> int | None:
    """尝试从异常里取出 HTTP 状态码。

    取不到返回 None：MCP SDK 把 4xx/5xx 包成自己的异常时状态码会丢失，
    此时统一降级为传输层错误。

    Args:
        exc: 待判断的异常。

    Returns:
        HTTP 状态码；取不到时为 None。
    """
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    return status if isinstance(status, int) else None


def classify_exception(exc: BaseException) -> tuple[str, RetryScope]:
    """把调用远端时抛出的异常分到四层之一。

    判定顺序有讲究：先看 HTTP 状态码（能细分鉴权与限流），
    再看是不是 JSON-RPC 协议错误，最后才按异常类型兜底。

    Args:
        exc: 调用远端时抛出的异常。

    Returns:
        (错误码, 重试作用域)。
    """
    # 取消：MCP SDK 内部取消（远端断连）按传输层故障处理
    if isinstance(exc, asyncio.CancelledError):
        return "MCP_TRANSPORT_ERROR", "same_args"

    # HTTP 状态码：能取到就按 401/403/429 细分
    status = _http_status(exc)
    if status is not None:
        if status in _AUTH_STATUS:
            return "MCP_AUTH_ERROR", "never"
        if status == _RATE_LIMIT_STATUS:
            return "MCP_RATE_LIMITED", "after_recovery"
        return "MCP_TRANSPORT_ERROR", "same_args"

    # JSON-RPC 协议错误：远端回了合规的错误响应
    if isinstance(exc, MCPError):
        # 远端内部错误（-32603）可能是瞬时的，值得同参重试一次
        if exc.code == INTERNAL_ERROR:
            return "MCP_REMOTE_INTERNAL_ERROR", "same_args"
        return "MCP_PROTOCOL_ERROR", "never"

    # MCP SDK 自己的传输层异常，以及 socket 层的连接错误
    # OSError 覆盖 ConnectionError / TimeoutError / socket.error
    if isinstance(exc, (httpx2.HTTPError, StreamableHTTPError, OSError)):
        return "MCP_TRANSPORT_ERROR", "same_args"

    # SDK 用 RuntimeError 表达协议违规（结构不合约、schema 非法）
    if isinstance(exc, RuntimeError):
        return "MCP_PROTOCOL_ERROR", "never"

    # 认不出来：fail-closed，不重试
    logger.warning(
        "mcp_error_unclassified type=%s error=%s",
        type(exc).__name__,
        exc,
    )
    return "MCP_PROTOCOL_ERROR", "never"
