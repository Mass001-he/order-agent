"""CLI 模式分派的测试：默认 / --chat-only / --local-only / --mcp-only / --list-tools。

全部 mock 掉 LLM 客户端与工具链会话，不联网。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import asynccontextmanager
from typing import Any

import pytest

from order_agent import main as main_module
from order_agent.llm.contracts import ChatResponse, Message
from order_agent.toolchain import build_toolchain

# ---------------------------------------------------------------- 假 LLM


class FakeLLM:
    """实现 LLMProvider 协议的假客户端。"""

    def __init__(self, responses: list[ChatResponse], model: str = "fake-model") -> None:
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
            allowlist=kwargs.get("allowlist"),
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
    assert "已挂载 2 个工具" in out
    assert "助手> 推荐生椰拿铁大杯" in out
    assert captured[0]["include_local"] is True
    assert captured[0]["include_mcp"] is True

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


def test_list_tools_prints_mounted_tools(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--list-tools 打印挂载的工具清单。"""
    _patch_toolchain(monkeypatch)

    main_module.main(["--list-tools"])

    out = capsys.readouterr().out
    assert "共挂载 2 个工具" in out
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