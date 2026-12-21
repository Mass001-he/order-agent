"""工具链装配：把本地工具与 MCP 工具合并成一条可对话的工具链。

装配分三步：
1. 收集候选工具——本地工具（tools/local.py）与远端工具（mcp/setup.py）；
2. 按权限白名单决定挂载哪些（见 permissions.py）；
3. 生成快照、运行时与执行上下文，交给 AgentLoop。

MCP 连接的生命周期由 :func:`toolchain_session` 托管：
连接必须活到整轮对话结束，否则中途的工具调用会失败。
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass

from .mcp.config import ServerSpec
from .mcp.connection import Connector, connect_servers
from .mcp.setup import DiscoveredServer, build_registry
from .permissions import PermissionGrant, resolve_grants
from .runtime.contracts import ExecutionContext
from .runtime.executor import ToolRuntime
from .runtime.registry import ToolDefinition, ToolRegistry, ToolSnapshot
from .tools.local import LOCAL_DEPENDENCY, build_local_tools

logger = logging.getLogger(__name__)

# 默认的会话身份（真实系统里应来自登录态）
DEFAULT_USER_ID = "cust-1001"
DEFAULT_TENANT_ID = "demo-tenant"


@dataclass(frozen=True)
class ToolChain:
    """一次会话挂载的工具链。

    Attributes:
        snapshot: 本次可见的工具快照（模型只看得到这里的工具）。
        runtime: 工具运行时，负责六道闸门与执行。
        context: 执行上下文（用户、租户、已授予权限）。
        grants: 权限授予结果。
        healthy_dependencies: 当前健康的前置依赖名集合。
    """

    snapshot: ToolSnapshot
    runtime: ToolRuntime
    context: ExecutionContext
    grants: PermissionGrant
    healthy_dependencies: frozenset[str]

    @property
    def tool_names(self) -> tuple[str, ...]:
        """本次挂载的工具名。"""
        return tuple(self.snapshot.tools.keys())

    @property
    def permissions(self) -> frozenset[str]:
        """本次授予的权限。"""
        return self.context.permissions


def build_toolchain(
    discovered: Sequence[DiscoveredServer] = (),
    *,
    include_local: bool = True,
    allowlist: frozenset[str] | None = None,
    user_id: str = DEFAULT_USER_ID,
    tenant_id: str = DEFAULT_TENANT_ID,
) -> ToolChain:
    """把本地工具与远端工具装配成一条工具链。

    Args:
        discovered: 已连接的 MCP Server（可为空）。
        include_local: 是否挂载本地画像工具。
        allowlist: 权限白名单；None 表示按已挂载工具的声明全量授予。
        user_id: 会话用户标识。
        tenant_id: 会话租户标识。

    Returns:
        装配好的工具链。
    """
    registry = ToolRegistry()
    routes: dict[str, str] = {}
    healthy: set[str] = set()
    candidates: list[ToolDefinition] = []

    if discovered:
        mcp_registry, mcp_routes, mcp_healthy = build_registry(discovered)
        registry = mcp_registry
        routes.update(mcp_routes)
        healthy.update(mcp_healthy)
        candidates.extend(
            registry.get(name, version) for name, version in mcp_routes.items()
        )

    if include_local:
        for tool in build_local_tools():
            if tool.name in routes:
                logger.warning("工具名冲突，跳过本地工具: %s", tool.name)
                continue
            registry.register(tool)
            routes[tool.name] = tool.version
            healthy.add(LOCAL_DEPENDENCY)
            candidates.append(tool)

    grants = resolve_grants(candidates, allowlist)
    mounted = set(grants.mounted_names)

    # 被白名单摘掉的工具直接不进快照：模型看不见它们，也不会再去调必然被拒的工具
    final_routes = {name: version for name, version in routes.items() if name in mounted}
    enabled = {name: True for name in final_routes}

    snapshot = registry.snapshot(final_routes, enabled)
    runtime = ToolRuntime(enabled, healthy_dependencies=healthy)
    context = ExecutionContext(
        user_id=user_id,
        tenant_id=tenant_id,
        permissions=grants.permissions,
    )

    logger.info(
        "toolchain_built mounted=%d denied=%d permissions=%s",
        len(snapshot.tools),
        len(grants.denied),
        ",".join(sorted(grants.permissions)),
    )

    return ToolChain(
        snapshot=snapshot,
        runtime=runtime,
        context=context,
        grants=grants,
        healthy_dependencies=frozenset(healthy),
    )


@asynccontextmanager
async def toolchain_session(
    specs: Sequence[ServerSpec],
    *,
    include_local: bool = True,
    include_mcp: bool = True,
    allowlist: frozenset[str] | None = None,
    user_id: str = DEFAULT_USER_ID,
    tenant_id: str = DEFAULT_TENANT_ID,
    degrade_on_mcp_failure: bool = True,
    connector: Connector | None = None,
    on_notice: Callable[[str], None] | None = None,
) -> AsyncIterator[ToolChain]:
    """打开一条工具链，并在整个上下文期间保持 MCP 连接存活。

    Args:
        specs: MCP Server 配置。
        include_local: 是否挂载本地画像工具。
        include_mcp: 是否连接 MCP Server。
        allowlist: 权限白名单；None 表示不限制。
        user_id: 会话用户标识。
        tenant_id: 会话租户标识。
        degrade_on_mcp_failure: MCP 全挂时是否降级为"只用本地工具"继续跑。
        connector: 连接器，默认用真实连接；测试可注入假连接器。
        on_notice: 提示回调（打印告警用），默认丢弃。

    Yields:
        装配好的工具链。

    Raises:
        RuntimeError: MCP 全部连接失败且不允许降级。
    """
    notice: Callable[[str], None] = on_notice or (lambda _message: None)
    servers: list[DiscoveredServer] = []

    async with AsyncExitStack() as stack:
        if include_mcp and specs:
            try:
                servers = list(
                    await stack.enter_async_context(
                        connect_servers(specs, connector=connector)
                    )
                )
            except Exception as exc:
                if not degrade_on_mcp_failure:
                    raise
                notice(f"MCP 连接失败：{exc}（本次降级为只用本地工具）")
        elif include_mcp:
            notice("没有配置任何 MCP Server，本次只用本地工具。")

        chain = build_toolchain(
            servers,
            include_local=include_local,
            allowlist=allowlist,
            user_id=user_id,
            tenant_id=tenant_id,
        )
        yield chain