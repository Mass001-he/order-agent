"""CLI 模式分派的测试：默认 / --chat-only / --local-only / --mcp-only / --list-tools。

全部 mock 掉 LLM 客户端与工具链会话，不联网。
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest

from order_agent import main as main_module
from order_agent.llm.contracts import (
    ChatDelta,
    ChatResponse,
    ChatStreamEnd,
    Message,
    StreamEvent,
    ToolCallRequest,
)
from order_agent.toolchain import build_toolchain

# ---------------------------------------------------------------- 假 LLM


class FakeLLM:
    """实现 LLMProvider 协议的假客户端。"""

    def __init__(self, responses: list[Any], model: str = "fake-model") -> None:
        self._responses = list(responses)
        self.model = model
        self.requests: list[dict[str, Any]] = []
        self.closed = False

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> ChatResponse:
        """按预设顺序返回响应，并记录请求参数。"""
        self.requests.append(
            {
                "messages": list(messages),
                "tools": tools,
                "tool_choice": tool_choice,
            }
        )
        return self._responses.pop(0)

    async def astream(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        """按预设顺序以流式事件返回响应，并记录请求参数。"""
        self.requests.append(
            {
                "messages": list(messages),
                "tools": tools,
                "tool_choice": tool_choice,
            }
        )
        result = self._responses.pop(0)
        if isinstance(result, list):
            # 预设为事件脚本：原样逐个产出
            for event in result:
                yield event
            return
        response: ChatResponse = result
        if response.content:
            yield ChatDelta(content=response.content)
        yield ChatStreamEnd(response)

    async def aclose(self) -> None:
        """释放资源。"""
        self.closed = True


@pytest.fixture(autouse=True)
def _reset_fakes() -> None:
    """占位 fixture：保留 autouse 结构，便于后续扩展共享状态。"""


def _text_response(text: str) -> ChatResponse:
    """构造一个纯文本回复。"""
    return ChatResponse(content=text)


def _patch_llm(
    monkeypatch: pytest.MonkeyPatch,
    responses: list[ChatResponse] | None = None,
) -> list[FakeLLM]:
    """替换 create_llm，返回一个用来断言的假客户端列表。"""
    created: list[FakeLLM] = []

    def factory(settings: Any, quota: Any = None) -> FakeLLM:
        if responses is not None:
            client = FakeLLM(responses)
        else:
            client = FakeLLM([_text_response("助手答复")])
        created.append(client)
        return client

    monkeypatch.setattr(main_module, "create_llm", factory)
    return created


def _patch_toolchain(
    monkeypatch: pytest.MonkeyPatch,
) -> list[dict[str, Any]]:
    """替换 toolchain_session，记录调用参数并返回只挂本地工具的工具链。"""
    captured: list[dict[str, Any]] = []

    @asynccontextmanager
    async def fake_session(specs: Any, **kwargs: Any):
        captured.append(kwargs)
        chain = build_toolchain(
            include_local=kwargs.get("include_local", True),
            include_shell=kwargs.get("include_shell", False),
            include_fs_tools=kwargs.get("include_fs_tools", False),
            allowlist=kwargs.get("allowlist"),
            user_id=kwargs.get("user_id", "cust-1001"),
            tenant_id=kwargs.get("tenant_id", "demo-tenant"),
            approval_store=kwargs.get("approval_store"),
        )
        yield chain

    monkeypatch.setattr(main_module, "toolchain_session", fake_session)
    return captured


def _make_input(answers: list[str]) -> Any:
    """构造一个按顺序返回答案的 input 替身。"""
    iterator = iter(answers)

    def fake_input(prompt: str = "") -> str:
        try:
            return next(iterator)
        except StopIteration:
            raise EOFError from None

    return fake_input


# ---------------------------------------------------------------- 用例


def test_default_mode_mounts_tools_and_calls_llm(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """默认模式挂载工具，并把 tools 参数传给模型。"""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    created: list[FakeLLM] = []

    def factory(settings: Any, quota: Any = None) -> FakeLLM:
        client = FakeLLM([_text_response("推荐生椰拿铁大杯")])
        created.append(client)
        return client

    monkeypatch.setattr(main_module, "create_llm", factory)
    captured = _patch_toolchain(monkeypatch)
    monkeypatch.setattr("builtins.input", _make_input(["我想喝咖啡", "exit"]))

    main_module.main([])

    out = capsys.readouterr().out
    assert "已挂载 3 个工具" in out
    assert "助手> 推荐生椰拿铁大杯" in out
    assert captured[0]["include_local"] is True
    assert captured[0]["include_mcp"] is True
    assert captured[0]["tenant_id"] == "tenant_a"

    request = created[0].requests[0]
    assert request["tools"]
    assert request["tool_choice"] == "auto"


def test_mcp_only_mode_excludes_local_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--mcp-only 只连 MCP，不挂本地工具。"""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    _patch_llm(monkeypatch)
    captured = _patch_toolchain(monkeypatch)
    monkeypatch.setattr("builtins.input", _make_input(["你好", "exit"]))

    main_module.main(["--mcp-only"])

    assert captured[0]["include_local"] is False
    assert captured[0]["include_mcp"] is True


def test_local_only_mode_skips_mcp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--local-only 不连 MCP。"""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    _patch_llm(monkeypatch)
    captured = _patch_toolchain(monkeypatch)
    monkeypatch.setattr("builtins.input", _make_input(["你好", "exit"]))

    main_module.main(["--local-only"])

    assert captured[0]["include_local"] is True
    assert captured[0]["include_mcp"] is False


def test_allow_permission_narrows_the_snapshot(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--allow-permission 会把白名单传给工具链，并据此摘掉工具。"""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    _patch_llm(monkeypatch)
    captured = _patch_toolchain(monkeypatch)
    monkeypatch.setattr("builtins.input", _make_input(["你好", "exit"]))

    main_module.main(["--allow-permission", "profile:read"])

    out = capsys.readouterr().out
    assert captured[0]["allowlist"] == frozenset({"profile:read"})
    assert "已授予权限：profile:read" in out


def test_tenant_id_flag_overrides_agent_tenant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--tenant-id 覆盖 AGENT_TENANT_ID 并传给工具链。"""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    _patch_llm(monkeypatch)
    captured = _patch_toolchain(monkeypatch)
    monkeypatch.setattr("builtins.input", _make_input(["你好", "exit"]))

    main_module.main(["--local-only", "--tenant-id", "tenant_b"])

    assert captured[0]["tenant_id"] == "tenant_b"


def test_list_tools_prints_mounted_tools(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--list-tools 打印挂载的工具清单。"""
    _patch_toolchain(monkeypatch)

    main_module.main(["--list-tools"])

    out = capsys.readouterr().out
    assert "共挂载 3 个工具" in out
    assert "local_get_user_location" in out
    assert "permission=profile:read" in out


def test_chat_only_mode_does_not_open_a_toolchain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--chat-only 不开工具链，也不建异步客户端。"""
    calls: list[dict[str, Any]] = []

    @asynccontextmanager
    async def fake_session(specs: Any, **kwargs: Any):
        calls.append(kwargs)
        yield build_toolchain(include_local=True)

    monkeypatch.setattr(main_module, "toolchain_session", fake_session)
    monkeypatch.setattr(
        main_module,
        "create_llm",
        lambda settings, quota=None: FakeLLM([_text_response("纯对话回复")]),
    )
    monkeypatch.setattr("builtins.input", _make_input(["你好", "exit"]))

    main_module.main(["--chat-only"])

    assert calls == []


def test_reset_command_clears_the_agent_session(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """/reset 在 Agent 模式下同样清空历史，开启新会话。"""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    created: list[FakeLLM] = []

    def factory(settings: Any, quota: Any = None) -> FakeLLM:
        client = FakeLLM([_text_response("第一轮"), _text_response("第二轮")])
        created.append(client)
        return client

    monkeypatch.setattr(main_module, "create_llm", factory)
    _patch_toolchain(monkeypatch)
    monkeypatch.setattr(
        "builtins.input", _make_input(["你好", "/reset", "第二个问题", "exit"])
    )

    main_module.main([])

    assert len(created[0].requests) == 2
    second_messages = created[0].requests[1]["messages"]
    assert [m.get("role") for m in second_messages] == ["system", "user"]
    assert second_messages[1]["content"] == "第二个问题"

    out = capsys.readouterr().out
    assert "已重置会话" in out


# --------------------------------------------------- shell / fs / 审批库开关


def test_default_mode_does_not_mount_shell_or_fs_tools(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """教学载体默认不挂载：两个开关默认 False。"""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    _patch_llm(monkeypatch)
    captured = _patch_toolchain(monkeypatch)
    monkeypatch.setattr("builtins.input", _make_input(["你好", "exit"]))

    main_module.main([])

    assert captured[0]["include_shell"] is False
    assert captured[0]["include_fs_tools"] is False
    assert "已挂载 3 个工具" in capsys.readouterr().out


def test_enable_shell_flag_mounts_the_shell_tool(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--enable-shell 才挂上 local_shell，并标注需审批/需确认。"""
    _patch_toolchain(monkeypatch)

    main_module.main(["--local-only", "--enable-shell", "--list-tools"])

    out = capsys.readouterr().out
    assert "共挂载 4 个工具" in out
    assert "local_shell" in out
    assert "permission=shell:exec" in out
    assert "需审批" in out
    assert "需确认" in out


def test_enable_fs_tools_flag_mounts_readonly_tools(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--enable-fs-tools 挂上三个只读文件工具（fs:read）。"""
    _patch_toolchain(monkeypatch)

    main_module.main(["--local-only", "--enable-fs-tools", "--list-tools"])

    out = capsys.readouterr().out
    assert "共挂载 6 个工具" in out
    for name in ("local_fs_read", "local_fs_list", "local_fs_grep"):
        assert name in out
    assert "permission=fs:read" in out


def test_approval_db_flag_overrides_store_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """--approval-db 优先于 .env 的 APPROVAL_DB_PATH。"""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    _patch_llm(monkeypatch)
    _patch_toolchain(monkeypatch)
    created: list[Any] = []

    class FakeStore:
        def __init__(self, path: Any) -> None:
            created.append(path)

        def close(self) -> None:
            return None

    monkeypatch.setattr(main_module, "SqliteApprovalStore", FakeStore)
    monkeypatch.setattr("builtins.input", _make_input(["exit"]))
    target = tmp_path / "custom-approvals.db"

    main_module.main(["--local-only", "--approval-db", str(target)])

    assert created == [target]


def test_approval_db_defaults_to_env_setting(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """不给 --approval-db 时读 APPROVAL_DB_PATH（conftest 指向 tmp_path）。"""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    _patch_llm(monkeypatch)
    _patch_toolchain(monkeypatch)
    created: list[Any] = []

    class FakeStore:
        def __init__(self, path: Any) -> None:
            created.append(path)

        def close(self) -> None:
            return None

    monkeypatch.setattr(main_module, "SqliteApprovalStore", FakeStore)
    monkeypatch.setattr("builtins.input", _make_input(["exit"]))

    main_module.main(["--local-only"])

    assert created == [tmp_path / "approvals.db"]


def test_enable_shell_prompts_once_and_persists_consumed_records(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """--enable-shell 端到端：一次交互落两条记录（审批+确认）并都被消费。"""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    responses = [
        ChatResponse(
            content=None,
            tool_calls=(
                ToolCallRequest(
                    id="call-shell-1",
                    name="local_shell",
                    arguments='{"command": "echo hello-from-shell"}',
                ),
            ),
        ),
        _text_response("命令已执行。"),
    ]
    created: list[FakeLLM] = []

    def factory(settings: Any, quota: Any = None) -> FakeLLM:
        client = FakeLLM(responses)
        created.append(client)
        return client

    monkeypatch.setattr(main_module, "create_llm", factory)
    _patch_toolchain(monkeypatch)
    db_path = tmp_path / "e2e-approvals.db"
    # 输入顺序：用户提问 -> 一次审批确认 y -> 退出
    monkeypatch.setattr(
        "builtins.input", _make_input(["帮我执行 echo", "y", "exit"])
    )

    main_module.main(
        ["--local-only", "--enable-shell", "--approval-db", str(db_path)]
    )

    out = capsys.readouterr().out
    assert "助手> 命令已执行。" in out
    assert "hello-from-shell" in out

    tool_messages = [
        m for m in created[0].requests[1]["messages"] if m.get("role") == "tool"
    ]
    payload = json.loads(tool_messages[0]["content"])
    assert payload["exit_code"] == 0
    assert "hello-from-shell" in payload["output"]
    assert payload["classification"] == "read"

    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(
            "SELECT channel, status, decided_by, tool_name, user_id, tenant_id "
            "FROM tool_approvals"
        ).fetchall()
    finally:
        conn.close()
    assert len(rows) == 2
    assert {row[0] for row in rows} == {"approval", "confirmation"}
    assert all(row[1] == "consumed" for row in rows)
    assert all(row[2] == "cli:user" for row in rows)
    assert all(row[3] == "local_shell" for row in rows)
    assert all(row[4] == "cust-1001" for row in rows)
    assert all(row[5] == "tenant_a" for row in rows)


def test_tool_round_streams_intermediate_text_before_final_reply(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """工具轮中间文本先流出，次轮最终回复另起一行；输出不重复。"""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    created: list[FakeLLM] = []

    def factory(settings: Any, quota: Any = None) -> FakeLLM:
        client = FakeLLM(
            [
                [
                    ChatDelta(content="我先查一下"),
                    ChatStreamEnd(
                        ChatResponse(
                            content="我先查一下",
                            tool_calls=(
                                ToolCallRequest(
                                    id="call-1",
                                    name="local_get_user_location",
                                    arguments="{}",
                                ),
                            ),
                        )
                    ),
                ],
                [
                    ChatDelta(content="你在"),
                    ChatDelta(content="朝阳门"),
                    ChatStreamEnd(ChatResponse(content="你在朝阳门")),
                ],
            ]
        )
        created.append(client)
        return client

    monkeypatch.setattr(main_module, "create_llm", factory)
    _patch_toolchain(monkeypatch)
    monkeypatch.setattr("builtins.input", _make_input(["我在哪", "exit"]))

    main_module.main(["--local-only"])

    out = capsys.readouterr().out
    assert "助手> 我先查一下\n助手> 你在朝阳门\n" in out
    assert out.count("助手> ") == 2
    assert len(created[0].requests) == 2
