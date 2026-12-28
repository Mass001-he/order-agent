"""只读工具 local_fs_list：列出 workspace 内目录项。

对齐 pi 的 ls 工具简化版：目录优先、按名排序、最多 200 条。
约束：effect=read，免审批；默认不挂载（--enable-fs-tools 开启）。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from pydantic import Field

from ..runtime.contracts import ExecutionContext, StrictModel, ToolBusinessError
from ..runtime.policy import ToolPolicy
from ..runtime.registry import ToolDefinition
from .fs_scope import FS_READ_PERMISSION, WorkspaceEscapeError, WorkspaceScope

# 单次列出的最大条目数
MAX_ENTRIES = 200


class FsListInput(StrictModel):
    """local_fs_list 入参。"""

    path: str = Field(default=".", description="workspace 内的相对目录路径")
    limit: int = Field(default=MAX_ENTRIES, ge=1, le=MAX_ENTRIES)


class FsEntry(StrictModel):
    """一个目录项。"""

    name: str
    kind: Literal["file", "dir", "other"]
    size: int | None = None


class FsListOutput(StrictModel):
    """local_fs_list 出参。"""

    path: str
    entries: list[FsEntry]
    truncated: bool = False


def _entry_for(child) -> FsEntry:
    """构造单个目录项描述。"""
    try:
        if child.is_dir():
            return FsEntry(name=child.name, kind="dir")
        if child.is_file():
            return FsEntry(name=child.name, kind="file", size=child.stat().st_size)
    except OSError:
        pass
    return FsEntry(name=child.name, kind="other")


def make_fs_list_handler(scope: WorkspaceScope):
    """构造 local_fs_list 的 handler。"""

    async def local_fs_list(
        params: Mapping[str, Any],
        context: ExecutionContext,
    ) -> Mapping[str, Any]:
        signal = context.signal
        if signal is not None:
            signal.throw_if_aborted()
        payload = FsListInput.model_validate(params)
        try:
            target = scope.resolve(payload.path)
        except WorkspaceEscapeError as exc:
            raise ToolBusinessError("PATH_OUT_OF_SCOPE", str(exc)) from exc
        if not target.is_dir():
            raise ToolBusinessError("NOT_A_DIRECTORY", f"不是目录: {payload.path}")

        children = [_entry_for(child) for child in target.iterdir()]
        if signal is not None:
            signal.throw_if_aborted()
        children.sort(key=lambda item: (item.kind != "dir", item.name.lower()))
        truncated = len(children) > payload.limit
        return FsListOutput(
            path=scope.display(target),
            entries=children[: payload.limit],
            truncated=truncated,
        ).model_dump()

    return local_fs_list


def build_fs_list_tool(scope: WorkspaceScope) -> ToolDefinition:
    """装配 local_fs_list 工具定义。"""
    return ToolDefinition(
        name="local_fs_list",
        version="1.0.0",
        description="列出 workspace 内某个目录的内容（目录优先，最多 200 条）",
        input_model=FsListInput,
        output_model=FsListOutput,
        handler=make_fs_list_handler(scope),
        policy=ToolPolicy(
            effect="read",
            risk="low",
            permission=FS_READ_PERMISSION,
            timeout_s=3.0,
            # 功能点：文件内容属外部数据，结果信任级别固定 untrusted
            result_trust="untrusted",
        ),
        source="local",
    )
