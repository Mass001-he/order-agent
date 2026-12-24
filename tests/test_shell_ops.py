"""本地 shell 执行后端测试：输出处理、环境剥离与真实子进程执行。"""

from __future__ import annotations

import asyncio
import os
import sys
import time
from pathlib import Path

import pytest

from order_agent.tools.shell import (
    DEFAULT_MAX_LINES,
    LocalShellOperations,
    ShellSpawnContext,
    build_sandbox_env,
    sanitize_output,
    spill_full_output,
    truncate_tail,
)

# ---------------------------------------------------------------- 输出处理


def test_sanitize_output_strips_ansi_and_control_chars() -> None:
    """ANSI 转义序列与不可见控制字符被剥掉，保留换行与制表符。"""
    raw = "\x1b[31mred\x1b[0m\x00x\ty\n"

    assert sanitize_output(raw) == "redx\ty\n"


def test_truncate_tail_keeps_last_lines() -> None:
    """超过行数上限时保留尾部（tail 截断）。"""
    text = "".join(f"line-{i}\n" for i in range(10))

    clipped, truncated = truncate_tail(text, max_lines=3)

    assert truncated is True
    assert clipped == "line-7\nline-8\nline-9\n"


def test_truncate_tail_keeps_under_byte_limit() -> None:
    """超过字节上限时按尾部的字节截断。"""
    clipped, truncated = truncate_tail("abcdef", max_lines=10, max_bytes=3)

    assert truncated is True
    assert clipped == "def"


def test_truncate_tail_returns_original_when_within_limits() -> None:
    """未超限时原样返回且不标记截断。"""
    clipped, truncated = truncate_tail("hello\nworld\n")

    assert truncated is False
    assert clipped == "hello\nworld\n"


def test_spill_full_output_writes_file(tmp_path: Path) -> None:
    """完整输出落临时文件，内容一致。"""
    path = spill_full_output("hello spill")

    assert path is not None
    target = Path(path)
    try:
        assert target.read_text(encoding="utf-8") == "hello spill"
    finally:
        target.unlink(missing_ok=True)


def test_build_sandbox_env_strips_dotenv_keys_and_sensitive_patterns(
    tmp_path: Path,
) -> None:
    """.env 里出现过的键与敏感模式键全部剥离，其余保留。"""
    env_file = tmp_path / ".env"
    env_file.write_text("MY_CUSTOM_SETTING=from-file\n", encoding="utf-8")
    base = {
        "MY_CUSTOM_SETTING": "from-file",
        "DEEPSEEK_API_KEY": "sk-secret",
        "GITHUB_TOKEN": "ghp-x",
        "DB_PASSWORD": "p",
        "AWS_CREDENTIAL": "c",
        "PATH": "/usr/bin",
        "HOME": "/home/x",
    }

    env = build_sandbox_env(env_file, base=base)

    assert env == {"PATH": "/usr/bin", "HOME": "/home/x"}


# ---------------------------------------------------------------- 真实执行


def _exec(
    workspace: Path,
    command: str,
    *,
    timeout_s: float = 30.0,
    spawn_hook=None,
):
    """用真实后端执行一条命令。"""
    ops = LocalShellOperations(workspace=workspace, spawn_hook=spawn_hook)
    spawn = ShellSpawnContext(
        command=command,
        cwd=workspace,
        env=build_sandbox_env(),
    )
    return asyncio.run(ops.exec(spawn, timeout_s=timeout_s))


def test_local_shell_runs_echo(tmp_path: Path) -> None:
    """普通命令正常执行并返回合并输出。"""
    result = _exec(tmp_path, "echo hello-shell")

    assert result.exit_code == 0
    assert result.timed_out is False
    assert "hello-shell" in result.output
    assert result.truncated is False
    assert result.full_output_path is None
    assert result.duration_ms >= 0


def test_local_shell_reports_nonzero_exit_code(tmp_path: Path) -> None:
    """非 0 退出码原样透传。"""
    result = _exec(tmp_path, "exit 3")

    assert result.exit_code == 3
    assert result.timed_out is False


def test_local_shell_timeout_kills_process(tmp_path: Path) -> None:
    """超时后杀进程并标记 timed_out。"""
    command = "Start-Sleep -Seconds 5" if os.name == "nt" else "sleep 5"

    result = _exec(tmp_path, command, timeout_s=0.5)

    assert result.timed_out is True
    assert result.exit_code != 0


def test_local_shell_truncates_large_output_and_spills(tmp_path: Path) -> None:
    """超大输出做 tail 截断，完整输出落临时文件。"""
    script = tmp_path / "emit.py"
    script.write_text(
        "for i in range(2500):\n    print(f'line-{i}')\n",
        encoding="utf-8",
    )
    prefix = "& " if os.name == "nt" else ""
    command = f'{prefix}"{sys.executable}" "{script}"'

    result = _exec(tmp_path, command, timeout_s=30.0)

    assert result.exit_code == 0
    assert result.truncated is True
    lines = result.output.splitlines()
    assert len(lines) == DEFAULT_MAX_LINES
    assert lines[-1] == "line-2499"

    assert result.full_output_path is not None
    full = Path(result.full_output_path)
    try:
        full_lines = full.read_text(encoding="utf-8").splitlines()
        assert len(full_lines) == 2500
        assert full_lines[0] == "line-0"
    finally:
        full.unlink(missing_ok=True)


def test_local_shell_runs_in_workspace(tmp_path: Path) -> None:
    """子进程的当前目录固定在 workspace 根。"""
    prefix = "& " if os.name == "nt" else ""
    command = f'{prefix}"{sys.executable}" -c "import os; print(os.getcwd())"'

    result = _exec(tmp_path, command)

    assert result.exit_code == 0
    assert os.path.normcase(result.output.strip()) == os.path.normcase(
        str(tmp_path.resolve())
    )


def test_spawn_hook_can_rewrite_command(tmp_path: Path) -> None:
    """spawn 前拦截点可以改写命令。"""

    def hook(spawn: ShellSpawnContext) -> ShellSpawnContext:
        return ShellSpawnContext(
            command="echo rewritten",
            cwd=spawn.cwd,
            env=spawn.env,
        )

    result = _exec(tmp_path, "echo original", spawn_hook=hook)

    assert "rewritten" in result.output
    assert "original" not in result.output


def test_missing_workspace_raises(tmp_path: Path) -> None:
    """工作目录不存在时抛 FileNotFoundError。"""
    missing = tmp_path / "missing"
    ops = LocalShellOperations(workspace=missing)
    spawn = ShellSpawnContext(
        command="echo x",
        cwd=missing,
        env=build_sandbox_env(),
    )

    with pytest.raises(FileNotFoundError):
        asyncio.run(ops.exec(spawn, timeout_s=1.0))


def test_local_shell_cancel_kills_process_tree(tmp_path: Path) -> None:
    """取消（Ctrl+C / runtime 取消）要杀整个进程树，不留下继续写文件的孤儿进程。"""
    marker = tmp_path / "should-not-exist.txt"
    if os.name == "nt":
        command = f"Start-Sleep -Seconds 2; Set-Content -Path '{marker}' -Value x"
    else:
        command = f"sleep 2; touch '{marker}'"

    async def scenario() -> None:
        ops = LocalShellOperations(workspace=tmp_path)
        spawn = ShellSpawnContext(
            command=command,
            cwd=tmp_path,
            env=build_sandbox_env(),
        )
        task = asyncio.create_task(ops.exec(spawn, timeout_s=30.0))
        await asyncio.sleep(1.0)
        began = time.perf_counter()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        elapsed = time.perf_counter() - began
        # 取消应立即生效，而不是等子进程睡完 2 秒
        assert elapsed < 1.5

    asyncio.run(scenario())
    # 如果进程树没杀干净，marker 会在剩下的时间里被写出来
    time.sleep(2.0)
    assert not marker.exists()
