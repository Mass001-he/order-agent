"""只读工具 local_fs_read：读取 workspace 内的文本文件。

对齐 pi 的 read 工具简化版：
- path 必须在 workspace 根内（realpath 沙箱，拒绝 .. 与 symlink 逃逸）；
- 支持 offset / limit 按行切片，默认上限 2000 行；
- 输出做 **head** 截断（2000 行 / 50KB），与 shell 的 tail 截断相反；
- 单文件大小上限 2MB，避免把大文件读进内存。

约束：effect=read，免审批；默认不挂载（--enable-fs-tools 开启）。
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import Field

from ..runtime.contracts import ExecutionContext, StrictModel, ToolBusinessError
from ..runtime.policy import ToolPolicy
from ..runtime.registry import ToolDefinition
from .fs_scope import FS_READ_PERMISSION, WorkspaceEscapeError, WorkspaceScope
from .shell import DEFAULT_MAX_BYTES, DEFAULT_MAX_LINES

# 单文件大小上限
MAX_FILE_BYTES = 2 * 1024 * 1024


class FsReadInput(StrictModel):
    """local_fs_read 入参。"""

    path: str = Field(min_length=1, description="workspace 内的相对文件路径")
    offset: int = Field(default=0, ge=0, description="起始行（0 基）")
    limit: int = Field(
        default=DEFAULT_MAX_LINES,
        ge=1,
        le=DEFAULT_MAX_LINES,
        description="最多读取行数",
    )


class FsReadOutput(StrictModel):
    """local_fs_read 出参。"""

    path: str
    content: str
    truncated: bool = False
    total_lines: int = 0


def make_fs_read_handler(scope: WorkspaceScope):
    """构造 local_fs_read 的 handler。"""

    async def local_fs_read(
        params: Mapping[str, Any],
        context: ExecutionContext,
    ) -> Mapping[str, Any]:
        signal = context.signal
        if signal is not None:
            signal.throw_if_aborted()
        payload = FsReadInput.model_validate(params)
        try:
            target = scope.resolve(payload.path)
        except WorkspaceEscapeError as exc:
            raise ToolBusinessError("PATH_OUT_OF_SCOPE", str(exc)) from exc
        if not target.is_file():
            raise ToolBusinessError("NOT_A_FILE", f"不是文件: {payload.path}")
        if target.stat().st_size > MAX_FILE_BYTES:
            raise ToolBusinessError(
                "FILE_TOO_LARGE", f"文件过大（>{MAX_FILE_BYTES} 字节）: {payload.path}"
            )

        text = target.read_text(encoding="utf-8", errors="replace")
        if signal is not None:
            signal.throw_if_aborted()
        lines = text.splitlines(keepends=True)
        selected = "".join(lines[payload.offset : payload.offset + payload.limit])
        truncated = payload.offset + payload.limit < len(lines)

        encoded = selected.encode("utf-8", errors="replace")
        if len(encoded) > DEFAULT_MAX_BYTES:
            selected = encoded[:DEFAULT_MAX_BYTES].decode("utf-8", errors="ignore")
            truncated = True

        return FsReadOutput(
            path=scope.display(target),
            content=selected,
            truncated=truncated,
            total_lines=len(lines),
        ).model_dump()

    return local_fs_read


def build_fs_read_tool(scope: WorkspaceScope) -> ToolDefinition:
    """装配 local_fs_read 工具定义。"""
    return ToolDefinition(
        name="local_fs_read",
        version="1.0.0",
        description="读取 workspace 内文本文件（支持 offset/limit 按行切片）",
        input_model=FsReadInput,
        output_model=FsReadOutput,
        handler=make_fs_read_handler(scope),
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
