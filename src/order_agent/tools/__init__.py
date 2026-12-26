"""工具实现层：本地工具与（后续的）MCP 工具。"""

from __future__ import annotations

from pathlib import Path

from ..runtime.registry import ToolDefinition
from .fs_grep import build_fs_grep_tool
from .fs_list import build_fs_list_tool
from .fs_read import build_fs_read_tool
from .fs_scope import WorkspaceScope
from .local import (
    build_local_tools,
    get_drink_preference,
    get_user_location,
)
from .shell import build_shell_tools
from .terminal import (
    FINISH_TASK_PERMISSION,
    FINISH_TASK_TOOL_NAME,
    build_finish_task_tool,
    finish_task,
)
from .transfer import (
    ACCOUNTS,
    build_transfer_tool,
    local_transfer,
    reset_accounts,
    transfer_precheck,
)


def build_fs_tools(workspace: Path | None = None) -> tuple[ToolDefinition, ...]:
    """装配三个只读文件工具（local_fs_read / local_fs_list / local_fs_grep）。

    Args:
        workspace: 工作区根目录；默认当前目录。

    Returns:
        三个只读工具的 ToolDefinition。
    """
    scope = WorkspaceScope.create(workspace)
    return (
        build_fs_read_tool(scope),
        build_fs_list_tool(scope),
        build_fs_grep_tool(scope),
    )


__all__ = [
    "ACCOUNTS",
    "FINISH_TASK_PERMISSION",
    "FINISH_TASK_TOOL_NAME",
    "build_finish_task_tool",
    "build_fs_tools",
    "build_local_tools",
    "build_shell_tools",
    "build_transfer_tool",
    "finish_task",
    "get_drink_preference",
    "get_user_location",
    "local_transfer",
    "reset_accounts",
    "transfer_precheck",
]
