"""MCP 连接层：把远端 MCP Server 连上，并把它们装配成本地工具链。

本模块只负责"连上远端"这件事：
- 逐个连接 MCP Server，单个失败只记日志，不影响其他 Server；
- 清理阶段的异常被隔离，不会盖掉真正的错误；
- 全部失败时抛 RuntimeError，提示配置或网络有问题。

连接的生命周期由调用方通过 :func:`connect_servers` 的上下文管理器掌控：
连接必须活到整轮对话结束，否则中途的工具调用会失败。

约束：只依赖 mcp SDK 与本项目的 mcp/runtime 包；不碰 LLM。
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import Any

from mcp import ClientSession
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

from .config import ServerSpec
from .setup import DiscoveredServer, build_registry

logger = logging.getLogger(__name__)

# 默认的 MCP 配置文件位置（项目根目录）
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "mcp.json"

# 连接器签名：(stack, spec) -> 已连接的 Server
Connector = Callable[[AsyncExitStack, ServerSpec], Any]

# anyio 内部取消的固定前缀（MCP SDK 的 task group 自己取消时用）
_ANYIO_CANCEL_PREFIX = "Cancelled via cancel scope "


def _is_internal_cancellation(exc: BaseException) -> bool:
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


class _QuietAsyncExitStack(AsyncExitStack):
    """清理阶段不抛异常的 AsyncExitStack。

    远端 MCP 的连接/会话在退出时可能自己报错（连接已断、任务组取消…），
    这些错误不应该盖掉真正的业务异常，所以这里统一吞掉并记日志。
    """

    async def __aexit__(self, exc_type: Any, exc_value: Any, exc_tb: Any) -> bool:
        """退出时屏蔽清理阶段的异常。

        Args:
            exc_type: 业务代码抛出的异常类型，没有则为 None。
            exc_value: 业务代码抛出的异常值。
            exc_tb: 业务代码抛出的异常回溯。

        Returns:
            清理阶段出错且业务本身没有异常时返回 True（吞掉清理错误）；
            业务本身有异常时返回 False（让业务异常继续往上抛）。
        """
        try:
            return bool(await super().__aexit__(exc_type, exc_value, exc_tb))
        except Exception as cleanup_error:
            logger.warning("mcp cleanup failed", exc_info=True)
            if exc_type is None:
                # 清理错误只在"业务代码本身没出错"时才可以安全吞掉
                return True
            # 业务本身有异常：让业务异常继续往上抛，清理错误只作为原因挂着
            raise exc_value from cleanup_error


async def _connect_one(stack: AsyncExitStack, spec: ServerSpec) -> DiscoveredServer:
    """连接单个 MCP Server 并拉取工具清单。

    Args:
        stack: 统一管理连接生命周期的栈。
        spec: Server 配置。

    Returns:
        已连接的 DiscoveredServer。

    Raises:
        Exception: 连接、握手或拉工具清单失败时原样抛出，由调用方决定是否继续。
    """
    # headers 通过自定义 http_client 带过去（SDK 的传输层不直接收 headers）
    http_client = await stack.enter_async_context(
        create_mcp_http_client(headers=dict(spec.headers))
    )
    read_stream, write_stream = await stack.enter_async_context(
        streamable_http_client(spec.url, http_client=http_client)
    )
    session = await stack.enter_async_context(ClientSession(read_stream, write_stream))
    await session.initialize()
    tools = tuple((await session.list_tools()).tools)
    return DiscoveredServer(spec=spec, client=session, tools=tools)


@asynccontextmanager
async def connect_servers(
    specs: Sequence[ServerSpec],
    connector: Connector | None = None,
) -> AsyncIterator[list[DiscoveredServer]]:
    """逐个连接 MCP Server。

    Args:
        specs: 要连接的 Server 列表。
        connector: 连接器，默认用 :func:`_connect_one`；测试可注入假连接器。

    Yields:
        成功连接的 Server 列表；全部 Server 都被显式禁用时为空列表。

    Raises:
        RuntimeError: 有待连接的 Server，但它们全部连接失败。
    """
    connect: Connector = connector or _connect_one

    async with _QuietAsyncExitStack() as stack:
        discovered: list[DiscoveredServer] = []
        skipped = [spec.name for spec in specs if not spec.enabled]
        active_specs = [spec for spec in specs if spec.enabled]
        if skipped:
            logger.info("mcp_server_disabled servers=%s", ",".join(skipped))

        if not active_specs:
            # 全部被显式禁用：这是主动选择而非连接失败，不该报错
            yield []
            return

        for spec in active_specs:
            try:
                server = await connect(stack, spec)
            except (KeyboardInterrupt, SystemExit):
                raise
            except asyncio.CancelledError as exc:
                # MCP SDK 内部取消：远端断连/超时时表现为 CancelledError，
                # 只捕 Exception 会漏掉它，一台 Server 抖动就会带崩整个进程
                if not _is_internal_cancellation(exc):
                    # 外层真的要停（比如 Ctrl+C），原样往上抛
                    raise
                logger.error("mcp_connect_failed server=%s error=%s", spec.name, exc)
                continue
            except Exception as exc:
                # 单个 Server 挂了就跳过，剩下的照常用
                logger.error("mcp_connect_failed server=%s error=%s", spec.name, exc)
                continue
            discovered.append(server)
            logger.info("mcp_connected server=%s tools=%d", spec.name, len(server.tools))

        if not discovered:
            raise RuntimeError(
                "没有可用的 MCP Server，请检查 MCP 配置文件、token 与网络连通性。"
            )
        yield discovered


async def load_mcp_tools(
    specs: Sequence[ServerSpec],
    connector: Connector | None = None,
) -> tuple[Any, dict[str, str], set[str]]:
    """连接 MCP Server 并装配成工具注册表。

    注意：这个函数返回后连接就断了，只适合"看一眼工具清单"的场景；
    需要在对话期间保持连接，请直接用 :func:`connect_servers`。

    Args:
        specs: 要连接的 Server 列表。
        connector: 连接器，默认用 :func:`_connect_one`；测试可注入假连接器。

    Returns:
        (注册表, 路由表, 健康依赖集合)。
    """
    async with connect_servers(specs, connector=connector) as discovered:
        return build_registry(discovered)