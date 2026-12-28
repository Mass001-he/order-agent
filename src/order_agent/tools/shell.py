"""本地 shell 工具（local_shell）：执行一条 shell 命令字符串。

严格参考 pi agent 的 bash / powershell 工具实现，并结合本项目治理模型：

- 入参是 shell 字符串（`command`）+ 可选 `timeout_s`（只能调小，上限 60s）；
- 工具内部**不做审批、不做命令分类**；审批与确认由 runtime 闸门 6/7 负责
  （静态策略取最严：effect=unknown / risk=high → 需审批 + 需确认）；
- 可插拔执行后端 `ShellOperations`（对应 pi 的 BashOperations），
  以及 spawn 前拦截点 `SpawnHook`（对应 pi 的 BashSpawnHook，可改写
  command / cwd / env）；
- 输出语义对齐 pi：stdout/stderr 合并同一流；2000 行 / 50KB 做 **tail 截断**；
  截断时完整输出落临时文件，路径通过 output 字段回给模型；
  超时杀进程树；被信号杀死退出码记 128 + signum；
- 安全护栏：子进程环境变量剥离 `.env` 注入键与敏感模式
  （*_KEY / *_TOKEN / *_SECRET / *_PASSWORD / *_CREDENTIAL），
  防止模型用 echo 之类读出 DEEPSEEK_API_KEY 等密钥。

约束：默认不挂载（由 toolchain 的 include_shell 开关控制）。
"""

from __future__ import annotations

import asyncio
import os
import re
import signal
import tempfile
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from dotenv import dotenv_values
from pydantic import Field

from ..approvals.classifier import classify_shell_command
from ..runtime.contracts import ExecutionContext, StrictModel
from ..runtime.policy import ToolPolicy
from ..runtime.registry import ToolDefinition

# 输出上限：2000 行 / 50KB（对齐 pi truncate.ts）
DEFAULT_MAX_LINES = 2000
DEFAULT_MAX_BYTES = 50 * 1024

# 策略级执行超时上限（秒）；调用级 timeout_s 只能调小
POLICY_TIMEOUT_S = 60.0

# ToolPolicy.timeout_s 需要略大于执行超时，留出杀进程树的余量
TOOL_POLICY_TIMEOUT_S = 75.0

# 权限键
SHELL_PERMISSION = "shell:exec"

# 环境变量敏感模式：命中即从子进程环境剥离
_SENSITIVE_ENV_PATTERN = re.compile(
    r"(_KEY|_TOKEN|_SECRET|_PASSWORD|_CREDENTIAL)", re.IGNORECASE
)

# ANSI 转义序列
_ANSI_PATTERN = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")

# 除 \n \r \t 外的控制字符
_CONTROL_PATTERN = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# Windows PowerShell：强制 UTF-8 输出（参考 pi powershell.ts）
_PS_UTF8_PREFIX = "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "

# Windows PowerShell 5.1：原生命令非 0 退出码透传
_PS_EXIT_SUFFIX = (
    "; if (-not $?) { if ($LASTEXITCODE) { exit $LASTEXITCODE } else { exit 1 } }"
)


# ---------------------------------------------------------------- 入参 / 出参


class ShellInput(StrictModel):
    """local_shell 入参。"""

    command: str = Field(min_length=1, description="要执行的 shell 命令字符串")
    timeout_s: float | None = Field(
        default=None,
        gt=0,
        description="调用级超时（秒），只能调小，不会超过 60s 上限",
    )


class ShellOutput(StrictModel):
    """local_shell 出参。

    Attributes:
        exit_code: 退出码（被信号杀死时 POSIX 记为 128 + signum）。
        timed_out: 是否因超时被杀。
        output: stdout+stderr 合并后的文本（已 tail 截断）。
        truncated: 输出是否被截断。
        full_output_path: 截断时完整输出落盘的临时文件路径。
        duration_ms: 执行耗时（毫秒）。
        classification: 命令分类标签（仅审计/提示，不是安全边界）。
        matched_rule: 命中的分类规则名。
    """

    exit_code: int
    timed_out: bool = False
    output: str
    truncated: bool = False
    full_output_path: str | None = None
    duration_ms: int = 0
    classification: Literal["read", "write", "dangerous"]
    matched_rule: str | None = None


# ---------------------------------------------------------------- 执行后端契约


@dataclass(frozen=True)
class ShellSpawnContext:
    """spawn 前的执行上下文（hook 可改写）。

    Attributes:
        command: 要执行的 shell 字符串。
        cwd: 工作目录（固定为 workspace 根）。
        env: 子进程环境变量（已做敏感键剥离）。
    """

    command: str
    cwd: Path
    env: Mapping[str, str]


# spawn 前拦截点：可改写 command / cwd / env（对应 pi 的 BashSpawnHook）
SpawnHook = Callable[[ShellSpawnContext], ShellSpawnContext]


@dataclass(frozen=True)
class ShellExecResult:
    """一次 shell 执行的原始结果。"""

    exit_code: int
    output: str
    timed_out: bool
    duration_ms: int
    truncated: bool = False
    full_output_path: str | None = None


@runtime_checkable
class ShellOperations(Protocol):
    """可插拔执行后端（对应 pi 的 BashOperations）。"""

    async def exec(
        self, spawn: ShellSpawnContext, *, timeout_s: float
    ) -> ShellExecResult:
        """执行命令并返回结果。"""
        ...


# ---------------------------------------------------------------- 输出处理


def sanitize_output(text: str) -> str:
    """剥离 ANSI 转义序列与不可见控制字符。"""
    cleaned = _ANSI_PATTERN.sub("", text)
    return _CONTROL_PATTERN.sub("", cleaned)


def truncate_tail(
    text: str,
    *,
    max_lines: int = DEFAULT_MAX_LINES,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> tuple[str, bool]:
    """对输出做 tail 截断（保留尾部）。

    Args:
        text: 原始输出文本。
        max_lines: 最多保留的行数。
        max_bytes: 最多保留的 UTF-8 字节数。

    Returns:
        (截断后的文本, 是否发生了截断)。
    """
    lines = text.splitlines(keepends=True)
    truncated = False
    if len(lines) > max_lines:
        lines = lines[-max_lines:]
        truncated = True
    result = "".join(lines)
    encoded = result.encode("utf-8", errors="replace")
    if len(encoded) > max_bytes:
        result = encoded[-max_bytes:].decode("utf-8", errors="ignore")
        truncated = True
    return result, truncated


def spill_full_output(text: str) -> str | None:
    """把完整输出写入临时文件，返回路径；失败返回 None。"""
    try:
        fd, path = tempfile.mkstemp(prefix="order-agent-shell-", suffix=".log")
        # newline="" 禁止文本模式把 \n 再翻译成 \r\n（否则 Windows 上会变 \r\r\n）
        with os.fdopen(
            fd, "w", encoding="utf-8", errors="replace", newline=""
        ) as handle:
            handle.write(text)
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
        return path
    except OSError:
        return None


def build_sandbox_env(
    env_file: Path | None = None,
    base: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """构造子进程环境变量：剥离 .env 注入键与敏感模式键。

    背景：config.py 在 import 期把 .env 全量灌进 os.environ，
    不剥离的话模型一句 echo $DEEPSEEK_API_KEY 就能读出密钥。

    Args:
        env_file: .env 路径；其出现过的键名全部剥离。
        base: 基础环境（默认 os.environ）。

    Returns:
        清洗后的环境变量字典。
    """
    source = dict(base if base is not None else os.environ)
    dotenv_keys: set[str] = set()
    if env_file is not None and env_file.is_file():
        try:
            dotenv_keys = {
                key.upper() for key in dotenv_values(env_file) if key
            }
        except OSError:
            dotenv_keys = set()
    return {
        key: value
        for key, value in source.items()
        if key.upper() not in dotenv_keys
        and not _SENSITIVE_ENV_PATTERN.search(key)
    }


# ---------------------------------------------------------------- 默认后端


class LocalShellOperations:
    """本机进程执行后端（asyncio 子进程）。

    - POSIX: ``bash -c <command>``（没有 bash 退化到 sh）
    - Windows: ``powershell.exe -NoLogo -NoProfile -NonInteractive -Command``
    - stdout/stderr 合并同一管道；超时杀进程树；退出码信号换算。
    """

    def __init__(
        self,
        *,
        workspace: Path | None = None,
        spawn_hook: SpawnHook | None = None,
    ) -> None:
        """初始化后端。

        Args:
            workspace: 工作目录根（spawn 前校验存在）。
            spawn_hook: spawn 前拦截点，可改写 command / cwd / env。
        """
        self._workspace = (workspace or Path.cwd()).resolve()
        self._spawn_hook = spawn_hook

    @property
    def workspace(self) -> Path:
        """工作目录根。"""
        return self._workspace

    def _build_argv(self, command: str) -> list[str]:
        """按平台构造真实 shell 进程的参数列表。"""
        if os.name == "nt":
            script = _PS_UTF8_PREFIX + command + _PS_EXIT_SUFFIX
            return [
                "powershell.exe",
                "-NoLogo",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                script,
            ]
        shell = "/bin/bash" if Path("/bin/bash").exists() else "/bin/sh"
        return [shell, "-c", command]

    async def _kill_tree(self, proc: asyncio.subprocess.Process) -> None:
        """杀掉整个进程树（POSIX 杀进程组；Windows 用 taskkill /T）。"""
        pid = proc.pid
        try:
            if os.name == "nt":
                killer = await asyncio.create_subprocess_exec(
                    "taskkill",
                    "/F",
                    "/T",
                    "/PID",
                    str(pid),
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                await asyncio.wait_for(killer.wait(), timeout=5.0)
            else:
                os.killpg(os.getpgid(pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError, asyncio.TimeoutError):
            pass
        try:
            if proc.returncode is None:
                proc.kill()
        except ProcessLookupError:
            pass

    async def _kill_and_reap(
        self, proc: asyncio.subprocess.Process
    ) -> bytes:
        """杀掉整个进程树并回收管道里剩余的输出。

        回收失败（超时 / 管道已关）时返回空字节，不把异常盖过调用方的取消。
        """
        await self._kill_tree(proc)
        try:
            raw, _ = await asyncio.wait_for(proc.communicate(), timeout=2.0)
        except (asyncio.TimeoutError, OSError):
            return b""
        return raw

    def _finalize(
        self,
        *,
        exit_code: int,
        text: str,
        timed_out: bool,
        duration_ms: int,
    ) -> ShellExecResult:
        """截断输出、落完整文件，产出 ShellExecResult。"""
        clipped, truncated = truncate_tail(text)
        full_path = spill_full_output(text) if truncated else None
        return ShellExecResult(
            exit_code=exit_code,
            output=clipped,
            timed_out=timed_out,
            duration_ms=duration_ms,
            truncated=truncated,
            full_output_path=full_path,
        )

    async def exec(
        self, spawn: ShellSpawnContext, *, timeout_s: float
    ) -> ShellExecResult:
        """启动子进程执行命令。

        Raises:
            FileNotFoundError: 工作目录不存在。
        """
        if self._spawn_hook is not None:
            spawn = self._spawn_hook(spawn)
        cwd = Path(spawn.cwd)
        if not cwd.is_dir():
            raise FileNotFoundError(f"工作目录不存在: {cwd}")

        env = dict(spawn.env)
        env.setdefault("PYTHONIOENCODING", "utf-8")
        if os.name == "nt":
            env.setdefault("POWERSHELL_TELEMETRY_OPTOUT", "1")

        argv = self._build_argv(spawn.command)
        creationflags = (
            0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW
        )
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            cwd=str(cwd),
            env=env,
            start_new_session=os.name != "nt",
            creationflags=creationflags,
        )

        started = time.perf_counter()
        timed_out = False
        try:
            raw, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
        except asyncio.TimeoutError:
            timed_out = True
            raw = await self._kill_and_reap(proc)
        except asyncio.CancelledError:
            # 外部取消（Ctrl+C / runtime 超时或主动中止）：先杀掉整个进程树
            # 再向上传播，否则孤儿进程会在后台继续跑
            await self._kill_and_reap(proc)
            raise
        duration_ms = int((time.perf_counter() - started) * 1000)

        returncode = proc.returncode
        if timed_out:
            exit_code = (
                returncode if returncode is not None and returncode >= 0 else -1
            )
        elif returncode is None:
            exit_code = 1
        elif returncode < 0:
            # POSIX：被信号杀死，退出码记 128 + signum（对齐 pi）
            exit_code = 128 + abs(returncode)
        else:
            exit_code = returncode

        text = sanitize_output(raw.decode("utf-8", errors="replace"))
        return self._finalize(
            exit_code=exit_code,
            text=text,
            timed_out=timed_out,
            duration_ms=duration_ms,
        )


# ---------------------------------------------------------------- handler / 装配


def make_shell_handler(
    operations: ShellOperations,
    *,
    workspace: Path,
    env_file: Path | None = None,
) -> Callable[[Mapping[str, Any], ExecutionContext], Any]:
    """构造 local_shell 的 handler。

    Args:
        operations: 可插拔执行后端。
        workspace: 工作目录根。
        env_file: .env 路径（用于剥离注入键）。

    Returns:
        async (params, context) -> Mapping 的处理器。
    """

    async def local_shell(
        params: Mapping[str, Any],
        context: ExecutionContext,
    ) -> Mapping[str, Any]:
        """执行一条 shell 命令并返回 ShellOutput。"""
        # 入口检查点：本轮已中止就不启动新进程
        signal = context.signal
        if signal is not None:
            signal.throw_if_aborted()
        # 防御式再校验：即使闸门已放过，这里也不信任入参
        payload = ShellInput.model_validate(params)
        classified = classify_shell_command(payload.command)
        timeout_s = POLICY_TIMEOUT_S
        if payload.timeout_s is not None:
            timeout_s = min(payload.timeout_s, POLICY_TIMEOUT_S)

        spawn = ShellSpawnContext(
            command=payload.command,
            cwd=workspace,
            env=build_sandbox_env(env_file),
        )
        result = await operations.exec(spawn, timeout_s=timeout_s)
        return ShellOutput(
            exit_code=result.exit_code,
            timed_out=result.timed_out,
            output=result.output,
            truncated=result.truncated,
            full_output_path=result.full_output_path,
            duration_ms=result.duration_ms,
            classification=classified.classification,
            matched_rule=classified.matched_rule,
        ).model_dump()

    return local_shell


def build_shell_tools(
    *,
    operations: ShellOperations | None = None,
    workspace: Path | None = None,
    env_file: Path | None = None,
    spawn_hook: SpawnHook | None = None,
) -> tuple[ToolDefinition, ...]:
    """装配 local_shell 工具定义。

    Args:
        operations: 执行后端；默认用 LocalShellOperations。
        workspace: 工作目录根；默认当前目录。
        env_file: .env 路径（用于剥离注入键）。
        spawn_hook: spawn 前拦截点（仅默认后端使用）。

    Returns:
        只含 local_shell 的工具定义元组。
    """
    resolved_workspace = (workspace or Path.cwd()).resolve()
    ops = operations or LocalShellOperations(
        workspace=resolved_workspace,
        spawn_hook=spawn_hook,
    )
    handler = make_shell_handler(
        ops,
        workspace=resolved_workspace,
        env_file=env_file,
    )
    return (
        ToolDefinition(
            name="local_shell",
            version="1.0.0",
            description=(
                "在本机执行一条 shell 命令并返回合并后的标准输出。"
                "命令是 shell 字符串（POSIX 走 bash -c，Windows 走 PowerShell）。"
                "所有调用都需要人工审批与用户确认。"
            ),
            input_model=ShellInput,
            output_model=ShellOutput,
            handler=handler,
            policy=ToolPolicy(
                effect="unknown",
                risk="high",
                permission=SHELL_PERMISSION,
                # 显式声明双通道；即使 effect=unknown 已派生，也不依赖隐式语义
                requires_approval=True,
                requires_confirmation=True,
                timeout_s=TOOL_POLICY_TIMEOUT_S,
                max_retries=0,
                # 功能点：命令输出属不可信外部数据，结果信任级别固定 untrusted
                result_trust="untrusted",
            ),
            source="local",
        ),
    )
