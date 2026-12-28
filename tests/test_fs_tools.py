"""只读文件工具测试：路径沙箱 + local_fs_read / local_fs_list / local_fs_grep。"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import pytest

from order_agent.runtime.contracts import ExecutionContext, ToolBusinessError, ToolCall
from order_agent.runtime.registry import ToolDefinition
from order_agent.toolchain import ToolchainOptions, build_toolchain
from order_agent.tools import build_fs_tools
from order_agent.tools.fs_read import MAX_FILE_BYTES
from order_agent.tools.fs_scope import (
    FS_READ_PERMISSION,
    WorkspaceEscapeError,
    WorkspaceScope,
)


def _context() -> ExecutionContext:
    return ExecutionContext(
        user_id="cust-1001",
        tenant_id="demo-tenant",
        permissions=frozenset({FS_READ_PERMISSION}),
    )


def _tools(workspace: Path) -> dict[str, ToolDefinition]:
    return {tool.name: tool for tool in build_fs_tools(workspace)}


# ---------------------------------------------------------------- 路径沙箱


def test_scope_resolves_nested_relative(tmp_path: Path) -> None:
    scope = WorkspaceScope.create(tmp_path)
    nested = tmp_path / "a" / "b.txt"
    nested.parent.mkdir(parents=True)
    nested.write_text("x", encoding="utf-8")

    assert scope.resolve("a/b.txt") == nested.resolve()
    assert scope.display(nested.resolve()) == "a/b.txt"


def test_scope_rejects_parent_escape(tmp_path: Path) -> None:
    scope = WorkspaceScope.create(tmp_path)

    with pytest.raises(WorkspaceEscapeError):
        scope.resolve("../outside.txt")


def test_scope_rejects_absolute_path_outside_root(tmp_path: Path) -> None:
    scope = WorkspaceScope.create(tmp_path)

    with pytest.raises(WorkspaceEscapeError):
        scope.resolve(str(tmp_path.parent))


def test_scope_rejects_symlink_escape(
    tmp_path: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """symlink 指向根外时，按 realpath 判定为越界。"""
    outside = tmp_path_factory.mktemp("outside")
    secret = outside / "secret.txt"
    secret.write_text("top-secret", encoding="utf-8")
    link = tmp_path / "link.txt"
    try:
        os.symlink(secret, link)
    except (OSError, NotImplementedError):
        pytest.skip("当前平台不允许创建 symlink")

    with pytest.raises(WorkspaceEscapeError):
        WorkspaceScope.create(tmp_path).resolve("link.txt")


# ---------------------------------------------------------------- fs_read


def _sample_workspace(tmp_path: Path) -> Path:
    (tmp_path / "notes.txt").write_text("l1\nl2\nl3\n", encoding="utf-8")
    return tmp_path


def test_fs_read_returns_content_and_metadata(tmp_path: Path) -> None:
    workspace = _sample_workspace(tmp_path)
    tool = _tools(workspace)["local_fs_read"]

    result = asyncio.run(tool.handler({"path": "notes.txt"}, _context()))

    assert result["path"] == "notes.txt"
    assert result["content"] == "l1\nl2\nl3\n"
    assert result["total_lines"] == 3
    assert result["truncated"] is False


def test_fs_read_offset_limit_truncates(tmp_path: Path) -> None:
    workspace = _sample_workspace(tmp_path)
    tool = _tools(workspace)["local_fs_read"]

    result = asyncio.run(
        tool.handler({"path": "notes.txt", "offset": 1, "limit": 1}, _context())
    )

    assert result["content"] == "l2\n"
    assert result["truncated"] is True
    assert result["total_lines"] == 3

    tail = asyncio.run(
        tool.handler({"path": "notes.txt", "offset": 3, "limit": 1}, _context())
    )
    assert tail["content"] == ""
    assert tail["truncated"] is False


def test_fs_read_rejects_directory(tmp_path: Path) -> None:
    tool = _tools(tmp_path)["local_fs_read"]

    with pytest.raises(ToolBusinessError) as exc_info:
        asyncio.run(tool.handler({"path": "."}, _context()))
    assert exc_info.value.code == "NOT_A_FILE"


def test_fs_read_rejects_path_escape(tmp_path: Path) -> None:
    tool = _tools(tmp_path)["local_fs_read"]

    with pytest.raises(ToolBusinessError) as exc_info:
        asyncio.run(tool.handler({"path": "../outside.txt"}, _context()))
    assert exc_info.value.code == "PATH_OUT_OF_SCOPE"


def test_fs_read_rejects_oversized_file(tmp_path: Path) -> None:
    (tmp_path / "big.txt").write_bytes(b"a" * (MAX_FILE_BYTES + 1))
    tool = _tools(tmp_path)["local_fs_read"]

    with pytest.raises(ToolBusinessError) as exc_info:
        asyncio.run(tool.handler({"path": "big.txt"}, _context()))
    assert exc_info.value.code == "FILE_TOO_LARGE"


# ---------------------------------------------------------------- fs_list


def test_fs_list_orders_dirs_first_and_reports_size(tmp_path: Path) -> None:
    (tmp_path / "zeta").mkdir()
    (tmp_path / "Alpha").mkdir()
    (tmp_path / "b.txt").write_text("abc", encoding="utf-8")
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    tool = _tools(tmp_path)["local_fs_list"]

    result = asyncio.run(tool.handler({"path": "."}, _context()))

    assert result["path"] == "."
    entries = result["entries"]
    assert [entry["name"] for entry in entries] == ["Alpha", "zeta", "a.txt", "b.txt"]
    assert [entry["kind"] for entry in entries] == ["dir", "dir", "file", "file"]
    assert entries[2]["size"] == 1
    assert entries[3]["size"] == 3
    assert result["truncated"] is False


def test_fs_list_limit_truncates(tmp_path: Path) -> None:
    for name in ("a.txt", "b.txt", "c.txt"):
        (tmp_path / name).write_text("x", encoding="utf-8")
    tool = _tools(tmp_path)["local_fs_list"]

    result = asyncio.run(tool.handler({"path": ".", "limit": 2}, _context()))

    assert len(result["entries"]) == 2
    assert result["truncated"] is True


def test_fs_list_rejects_file(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("x", encoding="utf-8")
    tool = _tools(tmp_path)["local_fs_list"]

    with pytest.raises(ToolBusinessError) as exc_info:
        asyncio.run(tool.handler({"path": "a.txt"}, _context()))
    assert exc_info.value.code == "NOT_A_DIRECTORY"


# ---------------------------------------------------------------- fs_grep


def test_fs_grep_finds_matches_and_skips_excluded_dirs(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text(
        "def foo():\n    return 1\n", encoding="utf-8"
    )
    (tmp_path / "src" / "other.py").write_text("bar = 2\n", encoding="utf-8")
    (tmp_path / "src" / "blob.bin").write_bytes(b"\x00\x01foo")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("foo = bar\n", encoding="utf-8")
    tool = _tools(tmp_path)["local_fs_grep"]

    result = asyncio.run(
        tool.handler({"pattern": "foo", "path": "."}, _context())
    )

    assert result["pattern"] == "foo"
    assert result["hits"] == ["src/app.py:1: def foo():"]
    assert result["truncated"] is False


def test_fs_grep_max_hits_truncates(tmp_path: Path) -> None:
    (tmp_path / "many.txt").write_text(
        "".join(f"hit-{i}\n" for i in range(5)), encoding="utf-8"
    )
    tool = _tools(tmp_path)["local_fs_grep"]

    result = asyncio.run(
        tool.handler({"pattern": "hit", "path": ".", "max_hits": 2}, _context())
    )

    assert len(result["hits"]) == 2
    assert result["hits"][0].startswith("many.txt:1:")
    assert result["truncated"] is True


def test_fs_grep_invalid_pattern(tmp_path: Path) -> None:
    tool = _tools(tmp_path)["local_fs_grep"]

    with pytest.raises(ToolBusinessError) as exc_info:
        asyncio.run(tool.handler({"pattern": "(", "path": "."}, _context()))
    assert exc_info.value.code == "INVALID_PATTERN"


def test_fs_grep_missing_path(tmp_path: Path) -> None:
    tool = _tools(tmp_path)["local_fs_grep"]

    with pytest.raises(ToolBusinessError) as exc_info:
        asyncio.run(tool.handler({"pattern": "x", "path": "nope"}, _context()))
    assert exc_info.value.code == "NOT_FOUND"


def test_fs_grep_rejects_path_escape(tmp_path: Path) -> None:
    tool = _tools(tmp_path)["local_fs_grep"]

    with pytest.raises(ToolBusinessError) as exc_info:
        asyncio.run(tool.handler({"pattern": "x", "path": ".."}, _context()))
    assert exc_info.value.code == "PATH_OUT_OF_SCOPE"


# ---------------------------------------------------------------- 工具定义与装配


def test_build_fs_tools_policies(tmp_path: Path) -> None:
    """三个只读工具：低风险、只读、免审批、同一权限键。"""
    tools = build_fs_tools(tmp_path)

    assert tuple(tool.name for tool in tools) == (
        "local_fs_read",
        "local_fs_list",
        "local_fs_grep",
    )
    for tool in tools:
        assert tool.source == "local"
        assert tool.policy.effect == "read"
        assert tool.policy.risk == "low"
        assert tool.policy.permission == FS_READ_PERMISSION
        assert tool.policy.needs_approval is False
        assert tool.policy.needs_confirmation is False


def test_fs_tools_execute_through_toolchain_runtime(tmp_path: Path) -> None:
    """经工具链装配后可免审批执行，越界路径被业务错误拦下。"""
    _sample_workspace(tmp_path)
    chain = build_toolchain(
        options=ToolchainOptions(
            include_local=True,
            include_fs_tools=True,
            workspace=tmp_path,
        ),
    )
    assert FS_READ_PERMISSION in chain.permissions

    ok = asyncio.run(
        chain.runtime.invoke(
            chain.snapshot,
            ToolCall(
                id="c1",
                name="local_fs_read",
                arguments={"path": "notes.txt"},
            ),
            chain.context,
        )
    )
    assert ok.is_error is False
    # 功能点：runtime.invoke 返回 RawToolResult，业务负载在 payload
    assert ok.payload["content"] == "l1\nl2\nl3\n"

    escaped = asyncio.run(
        chain.runtime.invoke(
            chain.snapshot,
            ToolCall(
                id="c2",
                name="local_fs_read",
                arguments={"path": "../outside.txt"},
            ),
            chain.context,
        )
    )
    assert escaped.is_error is True
    assert escaped.error is not None
    assert escaped.error.code == "PATH_OUT_OF_SCOPE"
