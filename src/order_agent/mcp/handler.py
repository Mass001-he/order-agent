"""MCP 工具处理器：把 MCP client 的 call_tool 包成内部 handler。

内部 handler 的形状是 ``async (params, context) -> Mapping``，
和本地工具完全一致，因此远端工具和本地工具能在同一条运行时链路上跑。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..runtime.contracts import ExecutionContext, Handler, ToolBusinessError
from .config import ServerSpec
from .normalize import normalize_mcp_result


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
        try:
            result = await client.call_tool(remote_name, dict(params))
        except Exception as exc:
            # 传输层失败（网络、鉴权、远端 5xx…）：可重试
            raise ToolBusinessError(
                "MCP_TRANSPORT_ERROR",
                f"远端 MCP 调用失败（{spec.name}）: {exc}",
                retryable=True,
            ) from exc

        # 业务失败由 normalize 自己抛，不在这里包成传输错误
        return normalize_mcp_result(spec, result)

    return handler