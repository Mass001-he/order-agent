"""工具链装配：把本地工具与 MCP 工具合并成一条可对话的工具链。

装配分三步：
1. 收集候选工具——本地工具（tools/local.py）与远端工具（mcp/setup.py）；
2. 按权限白名单决定挂载哪些（见 permissions.py）；
3. 生成快照、运行时与执行上下文，交给 AgentLoop。

MCP 连接的生命周期由 :func:`toolchain_session` 托管：
连接必须活到整轮对话结束，否则中途的工具调用会失败。

运行中禁用某个 MCP Server：:meth:`ToolChain.refresh` 会重新读 .env 里的
``MCP_DISABLED_SERVERS``，把该 Server 的工具从快照里摘掉（模型看不见了），
同时关掉运行时的开关（万一模型还在调，也会被闸门 3 拦下）。
已有连接不会断开——禁用只影响"能不能调"，不影响"连没连"。

策略拉黑（``MCP_DENIED_TOOLS``）：按工具名拉黑，命中的工具不进快照、
也不授予权限；运行时还有一道闸门 2 兜底。
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path

from .approvals.store import ApprovalStore
from .audit.decision import DecisionAuditor
from .audit.execution import ExecutionAuditor
from .llm.contracts import LLMProvider
from .mcp.config import ServerSpec, read_denied_tools, read_disabled_servers
from .mcp.connection import Connector, connect_servers
from .mcp.setup import DiscoveredServer, build_registry, normalize_tool_name
from .permissions import PermissionGrant, resolve_grants
from .planning.contracts import DEFAULT_MAX_REVISIONS
from .planning.executor import make_finish_task_plan_gate
from .planning.store import PlanStore
from .planning.tools import build_plan_tools
from .runtime.contracts import ExecutionContext
from .runtime.executor import ToolRuntime
from .runtime.registry import ToolDefinition, ToolRegistry, ToolSnapshot
from .tools import build_fs_tools, build_shell_tools
from .tools.local import build_local_tools
from .tools.terminal import FINISH_TASK_TOOL_NAME
from .trace.contracts import TraceSink

logger = logging.getLogger(__name__)

# 默认的会话身份（真实系统里应来自登录态）
DEFAULT_USER_ID = "cust-1001"
DEFAULT_TENANT_ID = "demo-tenant"


@dataclass(frozen=True, slots=True)
class ToolchainOptions:
    """工具链装配选项：一次会话挂载什么、以谁的身份挂。

    由 :func:`build_toolchain` 与 :func:`toolchain_session` 共用：
    连接期行为（include_mcp / degrade_on_mcp_failure / connector / on_notice）
    只被 :func:`toolchain_session` 使用，:func:`build_toolchain` 忽略它们。

    Attributes:
        include_local: 是否挂载本地画像工具。
        include_shell: 是否挂载 local_shell（教学载体，默认不挂）。
        include_fs_tools: 是否挂载只读文件工具（默认不挂）。
        include_mcp: 是否连接 MCP Server（仅连接期使用）。
        allowlist: 权限白名单；None 表示按已挂载工具的声明全量授予。
        disabled_servers: 启动时就被禁用的 MCP Server 名。
        denied_tools: 被策略拉黑的工具名；None 表示由 toolchain_session 从 .env 里读。
        user_id: 会话用户标识。
        tenant_id: 会话租户标识。
        approval_store: 审批存储；传给运行时做闸门 6/7 的凭证原子消费。
        decision_auditor: 决策审计器（功能点：runtime 闸门/审批决策同步落证）；
            传给 ToolRuntime，为 None 时运行时用无 sink 的默认实例。
        execution_auditor: 执行审计器（功能点：执行尝试生命周期只读落证）；
            传给 ToolRuntime，为 None 时运行时用无 sink 的默认实例。
        trace_sink: trace 落点（功能点：工具执行观测）；传给 ToolRuntime。
        trace_id: 会话追踪 ID；None 时自动生成。
        workspace: 新工具的工作区根目录（shell cwd 与只读文件沙箱）。
        env_path: .env 文件位置；用于运行时轮询禁用名单，
            也用于 shell 子进程环境剥离。
        degrade_on_mcp_failure: MCP 全挂时是否降级为"只用本地工具"继续跑
            （仅连接期使用）。
        connector: 连接器，默认用真实连接；测试可注入假连接器（仅连接期使用）。
        on_notice: 提示回调（打印告警用），默认丢弃（仅连接期使用）。
        plan_store: 计划存储（功能点：planning）。非 None 时：
            1) 挂载七个计划工具（create_plan/get_plan/list_plans/update_plan_step/
               patch_plan/replan/cancel_plan）；
            2) 给 finish_task 挂上计划完成预检查（活跃计划未完成时拒绝收束）。
        plan_llm: 供 create_plan / replan 内部 LLM 拆解步骤使用（TODO 实现时用）；
            为 None 时计划工具 handler 应返回可读错误。
        plan_max_revisions: 默认修订预算（来自 Settings.agent_plan_max_revisions）。
    """

    # 挂载选择
    include_local: bool = True
    include_shell: bool = False
    include_fs_tools: bool = False
    include_mcp: bool = True
    allowlist: frozenset[str] | None = None
    disabled_servers: frozenset[str] = frozenset()
    denied_tools: frozenset[str] | None = None
    # 会话身份与运行时依赖
    user_id: str = DEFAULT_USER_ID
    tenant_id: str = DEFAULT_TENANT_ID
    approval_store: ApprovalStore | None = None
    decision_auditor: DecisionAuditor | None = None
    execution_auditor: ExecutionAuditor | None = None
    trace_sink: TraceSink | None = None
    trace_id: str | None = None
    workspace: Path | None = None
    env_path: Path | None = None
    # ---- planning：计划存储 / 拆解 LLM / 修订预算 ----
    plan_store: PlanStore | None = None
    plan_llm: LLMProvider | None = None
    plan_max_revisions: int = DEFAULT_MAX_REVISIONS
    # 连接期行为（仅 toolchain_session 使用）
    degrade_on_mcp_failure: bool = True
    connector: Connector | None = None
    on_notice: Callable[[str], None] | None = None


@dataclass
class _LiveState:
    """会话期间可变的运行时状态。

    ToolChain 对外是 frozen 的只读视图，但"禁用名单""上次读文件的修改时间"
    这类东西必须能变，所以单独用一个可变对象带着。
    """

    disabled_servers: frozenset[str] = frozenset()
    disabled_dependencies: set[str] = field(default_factory=set)
    env_mtime: float | None = None


@dataclass(frozen=True)
class ToolChain:
    """一次会话挂载的工具链。

    Attributes:
        snapshot: 本次可见的工具快照（模型只看得到这里的工具）。
        runtime: 工具运行时，负责八道闸门与执行。
        context: 执行上下文（用户、租户、已授予权限）。
        grants: 权限授予结果。
        healthy_dependencies: 当前健康的前置依赖名集合。
        registry: 工具注册表，重建快照时用。
        mounted_routes: 已挂载工具的 工具名 -> 版本。
        enabled: 工具名 -> 是否启用；与 runtime 共享同一份引用。
        server_dependencies: MCP Server 名 -> 该 Server 的依赖名。
        env_path: .env 文件位置；用于轮询运行时的禁用名单。
        live: 会话期间的可变状态。
    """

    snapshot: ToolSnapshot
    runtime: ToolRuntime
    context: ExecutionContext
    grants: PermissionGrant
    healthy_dependencies: frozenset[str]
    registry: ToolRegistry
    mounted_routes: Mapping[str, str]
    enabled: dict[str, bool]
    server_dependencies: Mapping[str, str]
    env_path: Path | None
    live: _LiveState

    @property
    def tool_names(self) -> tuple[str, ...]:
        """本次挂载的工具名。"""
        return tuple(self.snapshot.tools.keys())

    @property
    def permissions(self) -> frozenset[str]:
        """本次授予的权限。"""
        return self.context.permissions

    def refresh(self) -> ToolSnapshot:
        """重新检查禁用名单，必要时重建工具快照。

        运行中改了 .env 里的 ``MCP_DISABLED_SERVERS`` 后，由 AgentLoop 每轮调一次：
        名单变了就把对应 Server 的工具从快照里摘掉（模型看不见了），
        同时关掉运行时的开关（万一模型还在调，也会被闸门 3 拦下）。
        已有连接不重连。

        Returns:
            当前可见的工具快照。
        """
        disabled = self._poll_disabled_servers()
        if disabled == self.live.disabled_servers:
            return self.snapshot

        self.live.disabled_servers = disabled
        self._apply_disabled_servers(disabled)
        return self.snapshot

    def _poll_disabled_servers(self) -> frozenset[str]:
        """按 .env 的修改时间判断禁用名单有没有变。

        没变就直接用缓存，避免每轮都去解析文件。

        Returns:
            当前生效的禁用名单。
        """
        if self.env_path is None:
            return self.live.disabled_servers

        try:
            mtime = self.env_path.stat().st_mtime
        except OSError:
            mtime = None
        if mtime == self.live.env_mtime:
            return self.live.disabled_servers

        self.live.env_mtime = mtime
        return read_disabled_servers(self.env_path)

    def _apply_disabled_servers(self, disabled: frozenset[str]) -> None:
        """把禁用名单落到运行时开关、健康依赖与快照上。"""
        # 1) 工具开关：被禁 Server 的工具关掉，其余保持开启
        for name, version in self.mounted_routes.items():
            tool = self.registry.get(name, version)
            server = tool.server
            is_disabled = server is not None and server in disabled
            self.runtime.set_tool_enabled(name, not is_disabled)

        # 2) 健康依赖：被禁 Server 的依赖同时摘掉（闸门 8 也会拦）
        current = {
            dependency
            for server, dependency in self.server_dependencies.items()
            if server in disabled
        }
        for dependency in self.live.disabled_dependencies - current:
            self.runtime.set_dependency_healthy(dependency, True)
        for dependency in current:
            self.runtime.set_dependency_healthy(dependency, False)
        self.live.disabled_dependencies = current

        # 3) 重建快照：被禁的工具从模型可见范围里消失
        snapshot = self.registry.snapshot(self.mounted_routes, self.enabled)
        object.__setattr__(self, "snapshot", snapshot)

        logger.info(
            "toolchain_refreshed disabled_servers=%s visible_tools=%d",
            ",".join(sorted(disabled)) or "-",
            len(snapshot.tools),
        )


def _is_denied_name(name: str, denied_tools: frozenset[str]) -> bool:
    """判断工具名是否在黑名单里（命名风格不敏感）。

    Args:
        name: 工具名（provider 侧的名字）。
        denied_tools: 被拉黑的工具名集合。

    Returns:
        True 表示这个工具被策略拉黑。
    """
    if not denied_tools:
        return False
    target = normalize_tool_name(name)
    return any(normalize_tool_name(item) == target for item in denied_tools)


def build_toolchain(
    discovered: Sequence[DiscoveredServer] = (),
    *,
    options: ToolchainOptions | None = None,
) -> ToolChain:
    """把本地工具与远端工具装配成一条工具链。

    Args:
        discovered: 已连接的 MCP Server（可为空）。
        options: 装配选项；为 None 时用默认值（只挂本地画像工具）。

    Returns:
        装配好的工具链。
    """
    opts = options or ToolchainOptions()
    include_local = opts.include_local
    include_shell = opts.include_shell
    include_fs_tools = opts.include_fs_tools
    allowlist = opts.allowlist
    disabled_servers = opts.disabled_servers
    denied_tools = opts.denied_tools or frozenset()
    approval_store = opts.approval_store
    decision_auditor = opts.decision_auditor
    execution_auditor = opts.execution_auditor
    trace_sink = opts.trace_sink
    trace_id = opts.trace_id
    workspace = opts.workspace
    user_id = opts.user_id
    tenant_id = opts.tenant_id
    env_path = opts.env_path
    plan_store = opts.plan_store
    plan_llm = opts.plan_llm
    plan_max_revisions = opts.plan_max_revisions

    registry = ToolRegistry()
    routes: dict[str, str] = {}
    healthy: set[str] = set()
    candidates: list[ToolDefinition] = []
    server_dependencies: dict[str, str] = {}

    if discovered:
        mcp_registry, mcp_routes, mcp_healthy = build_registry(
            discovered,
            denied_tools=denied_tools,
        )
        registry = mcp_registry
        routes.update(mcp_routes)
        healthy.update(mcp_healthy)
        candidates.extend(
            registry.get(name, version) for name, version in mcp_routes.items()
        )
        server_dependencies.update(
            {server.spec.name: server.spec.dependency for server in discovered}
        )

    if include_local:
        for tool in build_local_tools():
            if tool.name in routes:
                logger.warning("工具名冲突，跳过本地工具: %s", tool.name)
                continue
            # 功能点（planning）：finish_task 挂计划完成业务预检查——
            # 同一会话存在活跃未完成计划时拒绝结束（硬约束，fail-closed），
            # 无计划 / 计划已完成 / 已取消时放行（预检查时序在 RBAC 之后、审批之前）
            if tool.name == FINISH_TASK_TOOL_NAME and plan_store is not None:
                tool = replace(
                    tool, precheck=make_finish_task_plan_gate(plan_store)
                )
            if _is_denied_name(tool.name, denied_tools):
                # 拉黑的本地工具照样注册，但策略上标成不可调用
                tool = replace(tool, policy=replace(tool.policy, denied=True))
            registry.register(tool)
            routes[tool.name] = tool.version
            # 按工具声明的前置依赖标记健康（画像工具声明了 local-profile-store，
            # 转账工具不依赖外部服务）
            healthy.update(tool.policy.dependencies)
            candidates.append(tool)

    # 功能点（planning）：挂载计划工具（仅当装配了 PlanStore 时）。
    # 七个工具（增删改查 + 流程控制）走与本地工具相同的注册/拉黑/白名单/
    # 健康依赖链路；权限 plan:read / plan:write 可由白名单收紧。
    if plan_store is not None:
        for tool in build_plan_tools(
            plan_store,
            llm=plan_llm,
            default_max_revisions=plan_max_revisions,
        ):
            if tool.name in routes:
                logger.warning("工具名冲突，跳过计划工具: %s", tool.name)
                continue
            if _is_denied_name(tool.name, denied_tools):
                tool = replace(tool, policy=replace(tool.policy, denied=True))
            registry.register(tool)
            routes[tool.name] = tool.version
            # plan-store 依赖随挂载标记健康（否则闸门 8 会拦下所有计划工具）
            healthy.update(tool.policy.dependencies)
            candidates.append(tool)

    # 教学载体默认不挂：shell 与只读文件工具由显式开关控制
    extra_local: list[ToolDefinition] = []
    if include_fs_tools:
        extra_local.extend(build_fs_tools(workspace))
    if include_shell:
        extra_local.extend(build_shell_tools(workspace=workspace, env_file=env_path))
    for tool in extra_local:
        if tool.name in routes:
            logger.warning("工具名冲突，跳过本地工具: %s", tool.name)
            continue
        if _is_denied_name(tool.name, denied_tools):
            tool = replace(tool, policy=replace(tool.policy, denied=True))
        registry.register(tool)
        routes[tool.name] = tool.version
        candidates.append(tool)

    # 被策略拉黑的工具直接摘掉：模型看不见它们，也不会再去调必然被拒的工具
    denied_names = {tool.name for tool in candidates if tool.policy.denied}
    if denied_names:
        logger.info("toolchain_drop_denied tools=%s", ",".join(sorted(denied_names)))
        routes = {
            name: version for name, version in routes.items() if name not in denied_names
        }
        candidates = [tool for tool in candidates if tool.name not in denied_names]

    grants = resolve_grants(candidates, allowlist)
    mounted = set(grants.mounted_names)

    # 被白名单摘掉的工具直接不进快照：模型看不见它们，也不会再去调必然被拒的工具
    final_routes = {name: version for name, version in routes.items() if name in mounted}
    enabled = {name: True for name in final_routes}

    snapshot = registry.snapshot(final_routes, enabled)
    # 功能点：工具运行时接收决策/执行双审计与 trace 落点，
    # 与 AgentLoop 共用同一 trace_id 形成同一条追踪链
    runtime = ToolRuntime(
        enabled,
        healthy_dependencies=healthy,
        approval_store=approval_store,
        decision_auditor=decision_auditor,
        execution_auditor=execution_auditor,
        trace=trace_sink,
    )
    context = ExecutionContext(
        user_id=user_id,
        tenant_id=tenant_id,
        permissions=grants.permissions,
        trace_id=trace_id or uuid.uuid4().hex,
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
        registry=registry,
        mounted_routes=dict(final_routes),
        enabled=enabled,
        server_dependencies=server_dependencies,
        env_path=env_path,
        live=_LiveState(disabled_servers=disabled_servers),
    )


@asynccontextmanager
async def toolchain_session(
    specs: Sequence[ServerSpec],
    options: ToolchainOptions | None = None,
) -> AsyncIterator[ToolChain]:
    """打开一条工具链，并在整个上下文期间保持 MCP 连接存活。

    Args:
        specs: MCP Server 配置。
        options: 装配选项；为 None 时用默认值（只挂本地画像工具、不连 MCP）。
            其中 denied_tools 为 None 时从 options.env_path 指向的 .env 里读。

    Yields:
        装配好的工具链。

    Raises:
        RuntimeError: MCP 全部连接失败且不允许降级。
    """
    opts = options or ToolchainOptions()
    notice: Callable[[str], None] = opts.on_notice or (lambda _message: None)
    servers: list[DiscoveredServer] = []
    denied_tools = opts.denied_tools
    if denied_tools is None:
        denied_tools = read_denied_tools(opts.env_path)
    resolved = replace(opts, denied_tools=denied_tools)

    async with AsyncExitStack() as stack:
        if opts.include_mcp and specs:
            try:
                servers = list(
                    await stack.enter_async_context(
                        connect_servers(specs, connector=opts.connector)
                    )
                )
            except Exception as exc:
                if not opts.degrade_on_mcp_failure:
                    raise
                notice(f"MCP 连接失败：{exc}（本次降级为只用本地工具）")
        elif opts.include_mcp:
            notice("没有配置任何 MCP Server，本次只用本地工具。")

        chain = build_toolchain(servers, options=resolved)
        yield chain