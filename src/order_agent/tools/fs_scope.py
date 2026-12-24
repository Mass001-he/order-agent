"""只读工具共享的路径沙箱（非工具基础设施）。

职责：把模型给的相对路径解析到 workspace 根之下；
解析后（含 symlink 展开）必须仍在根内，拒绝 `..` 与 symlink 逃逸。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# 只读文件工具的权限键
FS_READ_PERMISSION = "fs:read"


class WorkspaceEscapeError(ValueError):
    """路径越出 workspace 根（含 .. 与 symlink 逃逸）。"""


@dataclass(frozen=True)
class WorkspaceScope:
    """workspace 路径沙箱。

    Attributes:
        root: 已解析的 workspace 根目录（绝对路径）。
    """

    root: Path

    @classmethod
    def create(cls, root: Path | None = None) -> "WorkspaceScope":
        """按给定根目录（默认当前目录）构造沙箱。"""
        return cls(root=(root or Path.cwd()).resolve())

    def resolve(self, relative: str) -> Path:
        """把相对路径解析成根内的绝对路径。

        Raises:
            WorkspaceEscapeError: 路径越出根目录（realpath 后判断，symlink 无效）。
        """
        candidate = (self.root / relative).resolve()
        if not candidate.is_relative_to(self.root):
            raise WorkspaceEscapeError(f"路径越出工作区: {relative}")
        return candidate

    def display(self, path: Path) -> str:
        """把根内绝对路径转成相对展示路径（posix 分隔符）。"""
        try:
            return path.relative_to(self.root).as_posix()
        except ValueError:
            return path.as_posix()
