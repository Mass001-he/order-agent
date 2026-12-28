"""只读工具 local_fs_grep：在 workspace 内按正则搜索文本文件。

对齐 pi 的 grep 工具简化版：
- 跳过 .git / .venv / node_modules / __pycache__ 等目录；
- 跳过超过 1MB 的文件与疑似二进制文件；
- 命中上限 200 条，超过即截断。

约束：effect=read，免审批；默认不挂载（--enable-fs-tools 开启）。
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import Field

from ..runtime.contracts import ExecutionContext, StrictModel, ToolBusinessError
from ..runtime.policy import ToolPolicy
from ..runtime.registry import ToolDefinition
from .fs_scope import FS_READ_PERMISSION, WorkspaceEscapeError, WorkspaceScope

# 跳过搜索的目录名
SKIP_DIRS = frozenset(
    {".git", ".venv", "node_modules", "__pycache__", ".pytest_cache", "dist", "build"}
)

# 单文件大小上限
MAX_GREP_FILE_BYTES = 1024 * 1024

# 单条命中展示的最大字符数
MAX_HIT_LINE_CHARS = 200

# 最多命中条数
MAX_HITS = 200


class FsGrepInput(StrictModel):
    """local_fs_grep 入参。"""

    pattern: str = Field(min_length=1, description="正则表达式")
    path: str = Field(default=".", description="workspace 内的相对路径（文件或目录）")
    max_hits: int = Field(default=MAX_HITS, ge=1, le=MAX_HITS)


class FsGrepOutput(StrictModel):
    """local_fs_grep 出参。"""

    pattern: str
    hits: list[str]
    truncated: bool = False


def _iter_files(target: Path) -> list[Path]:
    """按路径序产出待搜索文件（跳过排除目录）。"""
    if target.is_file():
        return [target]
    files: list[Path] = []
    for child in sorted(target.rglob("*")):
        if any(part in SKIP_DIRS for part in child.parts):
            continue
        if child.is_file():
            files.append(child)
    return files


def _looks_binary(path: Path) -> bool:
    """粗略判断是否二进制文件（前 1KB 含 NUL）。"""
    try:
        chunk = path.read_bytes()[:1024]
    except OSError:
        return True
    return b"\x00" in chunk


def make_fs_grep_handler(scope: WorkspaceScope):
    """构造 local_fs_grep 的 handler。"""

    async def local_fs_grep(
        params: Mapping[str, Any],
        context: ExecutionContext,
    ) -> Mapping[str, Any]:
        signal = context.signal
        if signal is not None:
            signal.throw_if_aborted()
        payload = FsGrepInput.model_validate(params)
        try:
            regex = re.compile(payload.pattern)
        except re.error as exc:
            raise ToolBusinessError(
                "INVALID_PATTERN", f"正则表达式不合法: {exc}"
            ) from exc
        try:
            target = scope.resolve(payload.path)
        except WorkspaceEscapeError as exc:
            raise ToolBusinessError("PATH_OUT_OF_SCOPE", str(exc)) from exc
        if not target.exists():
            raise ToolBusinessError("NOT_FOUND", f"路径不存在: {payload.path}")

        hits: list[str] = []
        truncated = False
        for file_path in _iter_files(target):
            if signal is not None:
                # 每个文件一次检查点：同步 handler 长期占着事件循环时，
                # 中止仍能通过 threading.Event 立即可见；睡眠让出一次调度
                signal.throw_if_aborted()
                await asyncio.sleep(0)
            try:
                if file_path.stat().st_size > MAX_GREP_FILE_BYTES or _looks_binary(file_path):
                    continue
                text = file_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            relative = scope.display(file_path)
            for lineno, line in enumerate(text.splitlines(), start=1):
                if lineno % 200 == 0 and signal is not None:
                    signal.throw_if_aborted()
                if regex.search(line) is None:
                    continue
                snippet = line.strip()[:MAX_HIT_LINE_CHARS]
                hits.append(f"{relative}:{lineno}: {snippet}")
                if len(hits) >= payload.max_hits:
                    truncated = True
                    break
            if truncated:
                break

        return FsGrepOutput(
            pattern=payload.pattern,
            hits=hits,
            truncated=truncated,
        ).model_dump()

    return local_fs_grep


def build_fs_grep_tool(scope: WorkspaceScope) -> ToolDefinition:
    """装配 local_fs_grep 工具定义。"""
    return ToolDefinition(
        name="local_fs_grep",
        version="1.0.0",
        description="在 workspace 内按正则搜索文本文件（命中上限 200 条）",
        input_model=FsGrepInput,
        output_model=FsGrepOutput,
        handler=make_fs_grep_handler(scope),
        policy=ToolPolicy(
            effect="read",
            risk="low",
            permission=FS_READ_PERMISSION,
            timeout_s=5.0,
            # 功能点：文件内容属外部数据，结果信任级别固定 untrusted
            result_trust="untrusted",
        ),
        source="local",
    )
