"""mcp/errors.py 的四层错误分类测试。

分类口径错了的代价很大：把协议错误当成传输错误，
会让永远不会成功的调用被反复重试。
"""

from __future__ import annotations

import asyncio

import httpx2
from mcp.shared.exceptions import MCPError
from mcp_types import INTERNAL_ERROR, INVALID_PARAMS

from order_agent.mcp.errors import classify_exception, is_internal_cancellation


class _FakeResponse:
    """只带状态码的假响应。"""

    def __init__(self, status_code: int) -> None:
        self.status_code = status_code


class _FakeHTTPError(Exception):
    """带 HTTP 状态码的假异常。"""

    def __init__(self, status_code: int) -> None:
        super().__init__(f"HTTP {status_code}")
        self.response = _FakeResponse(status_code)


# ---------------------------------------------------------------- 传输层


def test_internal_cancel_is_transport_error() -> None:
    """SDK 内部取消是链路故障，可以同参重试。"""
    assert classify_exception(asyncio.CancelledError()) == (
        "MCP_TRANSPORT_ERROR",
        "same_args",
    )


def test_socket_error_is_transport_error() -> None:
    """连接被重置属于链路故障。"""
    assert classify_exception(ConnectionError("连接被重置")) == (
        "MCP_TRANSPORT_ERROR",
        "same_args",
    )


def test_httpx_error_is_transport_error() -> None:
    """SDK 的 HTTP 异常属于链路故障。"""
    assert classify_exception(httpx2.HTTPError("boom")) == (
        "MCP_TRANSPORT_ERROR",
        "same_args",
    )


def test_server_error_status_is_transport_error() -> None:
    """5xx 归传输层：同参重试可能成功。"""
    assert classify_exception(_FakeHTTPError(500)) == (
        "MCP_TRANSPORT_ERROR",
        "same_args",
    )


# ---------------------------------------------------------------- 鉴权与限流


def test_auth_status_is_never_retried() -> None:
    """401/403 重试没有意义：token 不会自己变好。"""
    assert classify_exception(_FakeHTTPError(401)) == ("MCP_AUTH_ERROR", "never")
    assert classify_exception(_FakeHTTPError(403)) == ("MCP_AUTH_ERROR", "never")


def test_rate_limit_waits_for_recovery() -> None:
    """429 是"稍后"语义，不该立即同参重试。"""
    assert classify_exception(_FakeHTTPError(429)) == (
        "MCP_RATE_LIMITED",
        "after_recovery",
    )


# ---------------------------------------------------------------- 协议层


def test_jsonrpc_internal_error_is_retryable() -> None:
    """远端内部错误（-32603）可能是瞬时的，值得同参重试一次。"""
    assert classify_exception(MCPError(INTERNAL_ERROR, "内部错误")) == (
        "MCP_REMOTE_INTERNAL_ERROR",
        "same_args",
    )


def test_jsonrpc_other_error_is_protocol_error() -> None:
    """其它 JSON-RPC 错误重试无意义。"""
    assert classify_exception(MCPError(INVALID_PARAMS, "参数非法")) == (
        "MCP_PROTOCOL_ERROR",
        "never",
    )


def test_runtime_error_is_protocol_error() -> None:
    """SDK 用 RuntimeError 表达协议违规。"""
    assert classify_exception(RuntimeError("结构不合约")) == (
        "MCP_PROTOCOL_ERROR",
        "never",
    )


def test_unknown_exception_is_fail_closed() -> None:
    """认不出来的异常一律不重试。"""
    assert classify_exception(ValueError("说不清")) == (
        "MCP_PROTOCOL_ERROR",
        "never",
    )


# ---------------------------------------------------------------- 取消判定


def test_anyio_internal_cancel_is_detected() -> None:
    """anyio 内部取消带固定前缀，能被认出来。"""
    error = asyncio.CancelledError("Cancelled via cancel scope 1bb96588360")

    assert is_internal_cancellation(error) is True


def test_outer_cancel_is_not_internal() -> None:
    """外层取消（Ctrl+C）不能当成内部取消吞掉。"""
    assert is_internal_cancellation(asyncio.CancelledError()) is False