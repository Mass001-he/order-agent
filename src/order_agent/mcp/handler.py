"""MCP 工具处理器：把 MCP client 的 call_tool 包成内部 handler。

内部 handler 的形状是 ``async (params, context) -> Mapping``，
和本地工具完全一致，因此远端工具和本地工具能在同一条运行时链路上跑。
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Any

from ..runtime.contracts import ExecutionContext, Handler, ToolBusinessError
from .config import ServerSpec
from .errors import classify_exception, is_internal_cancellation
from .normalize import normalize_mcp_result


def _is_external_abort(context: ExecutionContext) -> bool:
    """判断当前 CancelledError 是不是外层（runtime / 用户）在中止本次调用。

    runtime 超时或主动中止时会 ``task.cancel()`` handler 任务；MCP SDK 内部的
    anyio task group 可能把这次取消包装成带 ``Cancelled via cancel scope``
    前缀的 CancelledError。只看前缀会把外层中止误判成链路故障并触发重试，
    所以先用中止信号与任务的取消计数判定外部中止。

    Args:
        context: 执行上下文（带本轮中止信号）。

    Returns:
        True 表示本次取消来自外层，必须原样上抛。
    """
    signal = context.signal
    if signal is not None and signal.aborted:
        return True
    current = asyncio.current_task()
    return current is not None and current.cancelling() > 0


def make_mcp_handler(client: Any, spec: ServerSpec, remote_name: str) -> Handler:
    """为某个远端工具生成处理器。

    Args:
        client: MCP 会话客户端，需支持 ``await client.call_tool(name, arguments)``。
        spec: Server 配置，用于错误信息与结果归一化口径。
        remote_name: 远端工具名。用参数捕获进闭包，避免循环变量串味。

    Returns:
        可直接注册进 ToolDefinition 的 handler。
    """

    async def handler(
        params: Mapping[str, Any],
        context: ExecutionContext,
    ) -> Mapping[str, Any]:
        """调用远端工具并归一化结果。"""
        signal = context.signal
        if signal is not None:
            signal.throw_if_aborted()
        try:
            result = await client.call_tool(remote_name, dict(params))
        except asyncio.CancelledError as exc:
            # MCP SDK 内部取消：远端断连表现为 CancelledError（BaseException 的
            # 子类，except Exception 抓不到）。内部取消按传输层故障处理，
            # 外层取消（runtime 超时 / 主动中止 / Ctrl+C）原样往上抛——
            # 外部中止判定优先于 anyio 前缀，避免中止被误判成链路故障。
            if _is_external_abort(context) or not is_internal_cancellation(exc):
                raise
            code, retry_scope = classify_exception(exc)
            raise ToolBusinessError(
                code,
                f"远端 MCP 调用失败（{spec.name}）: {exc}",
                retry_scope=retry_scope,
            ) from exc
        except Exception as exc:
            # 异常按四层分类：传输层可重试，协议层直接拒绝
            code, retry_scope = classify_exception(exc)
            raise ToolBusinessError(
                code,
                f"远端 MCP 调用失败（{spec.name}）: {exc}",
                retry_scope=retry_scope,
            ) from exc

        # 工具层与业务层失败由 normalize 自己抛，不在这里包成传输错误
        return normalize_mcp_result(spec, result)

    return handler