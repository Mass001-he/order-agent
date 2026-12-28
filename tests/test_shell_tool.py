"""local_shell 工具定义与 handler 测试（假执行后端，不起子进程）。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from order_agent.runtime.contracts import ExecutionContext, ToolCall
from order_agent.runtime.executor import ToolRuntime
from order_agent.runtime.registry import ToolRegistry
from order_agent.toolchain import ToolchainOptions, build_toolchain
from order_agent.tools.shell import (
    POLICY_TIMEOUT_S,
    SHELL_PERMISSION,
    ShellExecResult,
    ShellInput,
    ShellOutput,
    ShellSpawnContext,
    build_shell_tools,
    make_shell_handler,
)


class FakeOperations:
    """记录调用参数的假执行后端。"""

    def __init__(self, result: ShellExecResult | None = None) -> None:
        self.calls: list[tuple[ShellSpawnContext, float]] = []
        self.result = result or ShellExecResult(
            exit_code=0,
            output="ok",
            timed_out=False,
            duration_ms=7,
        )

    async def exec(
        self, spawn: ShellSpawnContext, *, timeout_s: float
    ) -> ShellExecResult:
        """记录参数并返回预设结果。"""
        self.calls.append((spawn, timeout_s))
        return self.result


def _context(
    *,
    approved: frozenset[str] = frozenset(),
    confirmed: frozenset[str] = frozenset(),
) -> ExecutionContext:
    return ExecutionContext(
        user_id="cust-1001",
        tenant_id="demo-tenant",
        permissions=frozenset({SHELL_PERMISSION}),
        approved_call_ids=approved,
        confirmed_call_ids=confirmed,
    )


# ---------------------------------------------------------------- 工具定义


def test_shell_tool_policy_is_strictest_tier(tmp_path: Path) -> None:
    """shell 工具静态策略取最严：unknown / high / 审批 + 确认 / 不重试。"""
    (tool,) = build_shell_tools(
        operations=FakeOperations(),
        workspace=tmp_path,
    )

    assert tool.name == "local_shell"
    assert tool.source == "local"
    assert tool.version == "1.0.0"
    policy = tool.policy
    assert policy.effect == "unknown"
    assert policy.risk == "high"
    assert policy.permission == SHELL_PERMISSION
    assert policy.requires_approval is True
    assert policy.requires_confirmation is True
    assert policy.needs_approval is True
    assert policy.needs_confirmation is True
    assert policy.max_retries == 0
    assert policy.retry_eligible is False
    assert policy.idempotent is False
    assert policy.needs_lock is True


def test_shell_input_validation() -> None:
    """空命令与非法 timeout 都被入参契约拦下。"""
    with pytest.raises(ValidationError):
        ShellInput.model_validate({"command": ""})
    with pytest.raises(ValidationError):
        ShellInput.model_validate({"command": "echo x", "timeout_s": 0})
    with pytest.raises(ValidationError):
        ShellInput.model_validate({"command": "echo x", "timeout_s": -1})
    with pytest.raises(ValidationError):
        ShellInput.model_validate({"command": "echo x", "extra": 1})


# ---------------------------------------------------------------- handler


def test_handler_passes_command_cwd_and_sanitized_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """handler 把命令/工作目录/清洗后的环境交给后端并回填分类结果。"""
    custom_env = tmp_path / "custom.env"
    custom_env.write_text("MY_CUSTOM_SETTING=from-file\n", encoding="utf-8")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-secret")
    monkeypatch.setenv("MY_CUSTOM_SETTING", "from-file")

    ops = FakeOperations()
    handler = make_shell_handler(ops, workspace=tmp_path, env_file=custom_env)

    result = asyncio.run(
        handler({"command": "python script.py", "timeout_s": 5}, _context())
    )

    assert len(ops.calls) == 1
    spawn, timeout_s = ops.calls[0]
    assert spawn.command == "python script.py"
    assert spawn.cwd == tmp_path
    assert timeout_s == 5.0
    assert "DEEPSEEK_API_KEY" not in spawn.env
    assert "MY_CUSTOM_SETTING" not in spawn.env

    payload = ShellOutput.model_validate(result)
    assert payload.exit_code == 0
    assert payload.output == "ok"
    assert payload.classification == "write"
    assert payload.matched_rule is None


def test_handler_clamps_timeout_and_classifies_commands(tmp_path: Path) -> None:
    """timeout_s 只能调小；分类标签写入出参。"""
    ops = FakeOperations()
    handler = make_shell_handler(ops, workspace=tmp_path)

    read_result = asyncio.run(handler({"command": "ls -la", "timeout_s": 999}, _context()))
    assert ops.calls[0][1] == POLICY_TIMEOUT_S
    assert read_result["classification"] == "read"
    assert read_result["matched_rule"] == "read-whitelist"

    danger_result = asyncio.run(handler({"command": "rm -rf /"}, _context()))
    assert ops.calls[1][1] == POLICY_TIMEOUT_S
    assert danger_result["classification"] == "dangerous"
    assert danger_result["matched_rule"] == "rm-recursive-force-root"


def test_handler_returns_full_output_schema(tmp_path: Path) -> None:
    """截断信息与完整输出路径原样透传到出参。"""
    ops = FakeOperations(
        ShellExecResult(
            exit_code=2,
            output="tail",
            timed_out=True,
            duration_ms=42,
            truncated=True,
            full_output_path="/tmp/full.log",
        )
    )
    handler = make_shell_handler(ops, workspace=tmp_path)

    result = asyncio.run(handler({"command": "echo x"}, _context()))

    payload = ShellOutput.model_validate(result)
    assert payload.exit_code == 2
    assert payload.timed_out is True
    assert payload.output == "tail"
    assert payload.truncated is True
    assert payload.full_output_path == "/tmp/full.log"
    assert payload.duration_ms == 42
    assert payload.classification == "read"


# ---------------------------------------------------------------- 运行时


def _shell_snapshot(
    tmp_path: Path, ops: FakeOperations
) -> ToolRegistry:
    registry = ToolRegistry()
    for tool in build_shell_tools(operations=ops, workspace=tmp_path):
        registry.register(tool)
    return registry


def test_runtime_executes_shell_after_both_credentials(tmp_path: Path) -> None:
    """拿齐审批 + 确认凭证后执行；非 0 退出码仍按成功结果返回。"""
    ops = FakeOperations(
        ShellExecResult(exit_code=3, output="boom", timed_out=False, duration_ms=1)
    )
    registry = _shell_snapshot(tmp_path, ops)
    snapshot = registry.snapshot({"local_shell": "1.0.0"}, {"local_shell": True})
    runtime = ToolRuntime({"local_shell": True}, set())
    call = ToolCall(
        id="call-1",
        name="local_shell",
        arguments={"command": "echo boom"},
    )

    denied = asyncio.run(runtime.invoke(snapshot, call, _context()))
    assert denied.is_error is True
    assert denied.error is not None
    assert denied.error.code == "APPROVAL_REQUIRED"
    assert ops.calls == []

    allowed = asyncio.run(
        runtime.invoke(
            snapshot,
            call,
            _context(approved=frozenset({"call-1"}), confirmed=frozenset({"call-1"})),
        )
    )
    assert allowed.is_error is False
    assert allowed.error is None
    assert len(ops.calls) == 1
    # 功能点：runtime.invoke 返回 RawToolResult，业务负载在 payload
    assert allowed.payload["exit_code"] == 3
    assert allowed.payload["output"] == "boom"


# ---------------------------------------------------------------- 工具链装配


def test_toolchain_mounts_shell_only_when_enabled(tmp_path: Path) -> None:
    """tutorial 载体默认不挂；显式开关才进快照并授予权限。"""
    default_chain = build_toolchain(options=ToolchainOptions(include_local=True))
    assert "local_shell" not in default_chain.tool_names
    assert SHELL_PERMISSION not in default_chain.permissions

    enabled = build_toolchain(
        options=ToolchainOptions(
            include_local=True,
            include_shell=True,
            include_fs_tools=True,
            workspace=tmp_path,
        ),
    )
    assert "local_shell" in enabled.tool_names
    assert "local_fs_read" in enabled.tool_names
    assert SHELL_PERMISSION in enabled.permissions
