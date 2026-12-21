"""权限策略：决定这次会话挂载哪些工具、授予哪些权限。

三条规则，缺一不可：
1. 工具自己声明需要什么权限（ToolDefinition.permission，由策略表决定）；
2. 本次会话实际授予哪些权限（ExecutionContext.permissions）；
3. 运行时闸门 4 校验两者是否匹配。

默认策略（开发态）：**按已挂载工具的声明授予权限**，
也就是"挂了什么工具就给什么权限"，保证工具真的能被调到。

收紧策略：传入权限白名单后，只有声明的权限落在白名单里的工具才会被挂载，
其余工具直接从快照里拿掉——模型看不见它们，也不会再去调必然被拒的工具。
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .runtime.registry import ToolDefinition


@dataclass(frozen=True)
class PermissionGrant:
    """一次会话的权限授予结果。

    Attributes:
        permissions: 本次会话实际授予的权限标识集合。
        mounted: 允许挂载、模型可见的工具。
        denied: 因为不在白名单里而被摘掉的工具。
    """

    permissions: frozenset[str]
    mounted: tuple[ToolDefinition, ...]
    denied: tuple[ToolDefinition, ...]

    @property
    def mounted_names(self) -> tuple[str, ...]:
        """已挂载工具的名字。"""
        return tuple(tool.name for tool in self.mounted)

    @property
    def denied_names(self) -> tuple[str, ...]:
        """被摘掉的工具的名字。"""
        return tuple(tool.name for tool in self.denied)


def parse_allowlist(raw: str | None) -> frozenset[str] | None:
    """把命令行或环境变量里的权限列表解析成白名单。

    Args:
        raw: 逗号分隔的权限标识；为空或 None 表示不限制。

    Returns:
        权限白名单；None 表示"按已挂载工具的声明全量授予"。
    """
    if raw is None:
        return None
    items = [item.strip() for item in raw.split(",")]
    cleaned = {item for item in items if item}
    return frozenset(cleaned) if cleaned else None


def resolve_grants(
    tools: Iterable[ToolDefinition],
    allowlist: frozenset[str] | None = None,
) -> PermissionGrant:
    """按白名单算出这次的权限授予结果。

    Args:
        tools: 候选工具（本地工具 + MCP 工具）。
        allowlist: 权限白名单；None 表示不额外限制。

    Returns:
        权限授予结果：授予的权限、挂载的工具、被摘掉的工具。
    """
    candidates = tuple(tools)

    if allowlist is None:
        permissions = frozenset(tool.policy.permission for tool in candidates)
        return PermissionGrant(
            permissions=permissions,
            mounted=candidates,
            denied=(),
        )

    mounted = tuple(tool for tool in candidates if tool.policy.permission in allowlist)
    denied = tuple(tool for tool in candidates if tool.policy.permission not in allowlist)
    permissions = frozenset(tool.policy.permission for tool in mounted)
    return PermissionGrant(
        permissions=permissions,
        mounted=mounted,
        denied=denied,
    )


def merge_allowlists(
    cli_allowlist: Sequence[str] | None,
    env_allowlist: str | None,
) -> frozenset[str] | None:
    """合并命令行与环境变量里的权限白名单。

    命令行优先：只要命令行给了白名单，就不再看环境变量。

    Args:
        cli_allowlist: 命令行给的权限列表（可为空）。
        env_allowlist: 环境变量里的逗号分隔权限列表。

    Returns:
        合并后的白名单；None 表示不限制。
    """
    if cli_allowlist:
        return frozenset(item.strip() for item in cli_allowlist if item.strip())
    return parse_allowlist(env_allowlist)