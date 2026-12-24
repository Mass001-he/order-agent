"""main.py 纯对话模式（--chat-only）的 CLI 测试。

全部 mock 掉 llm.complete，不联网。
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any

import pytest

from order_agent import main as main_module
from order_agent.agent.prompts import SYSTEM_PROMPT
from order_agent.config import Settings
from order_agent.llm import ChatResponse, LLMError, LLMQuotaExceeded
from order_agent.llm.contracts import ChatDelta, ChatStreamEnd, Message, StreamEvent


class FakeLLM:
    """实现 LLMProvider 协议的假客户端。"""

    def __init__(self, responses: list[Any] | None = None) -> None:
        self.calls: list[list[Message]] = []
        self.closed = False
        self._responses = list(responses or [])

    @property
    def model(self) -> str:
        return "fake-model"

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> ChatResponse:
        """按预设顺序返回响应；预设里放异常则抛出。"""
        self.calls.append(list(messages))
        if not self._responses:
            return ChatResponse(content="默认回复")
        result = self._responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    async def astream(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        """按预设顺序以流式事件返回响应；预设里放异常则抛出。"""
        self.calls.append(list(messages))
        if not self._responses:
            yield ChatDelta(content="默认回复")
            yield ChatStreamEnd(ChatResponse(content="默认回复"))
            return
        result = self._responses.pop(0)
        if isinstance(result, Exception):
            raise result
        if isinstance(result, list):
            # 预设为事件脚本：原样逐个产出（元素也可为异常，模拟流中断）
            for event in result:
                if isinstance(event, Exception):
                    raise event
                yield event
            return
        if result.content:
            yield ChatDelta(content=result.content)
        yield ChatStreamEnd(result)

    async def aclose(self) -> None:
        """释放资源。"""
        self.closed = True


def _make_input(answers: list[str]) -> Any:
    """构造一个按顺序返回答案的 input 替身。"""
    iterator = iter(answers)

    def fake_input(prompt: str = "") -> str:
        try:
            return next(iterator)
        except StopIteration:
            raise EOFError from None

    return fake_input


def _patch_llm(monkeypatch: pytest.MonkeyPatch, llm: FakeLLM) -> list[Settings]:
    """把 create_llm 换成假实现，并返回捕获到的 settings 列表。"""
    captured: list[Settings] = []

    def fake_create_llm(settings: Settings, quota: Any = None) -> FakeLLM:
        captured.append(settings)
        return llm

    monkeypatch.setattr(main_module, "create_llm", fake_create_llm)
    return captured


def test_chat_calls_llm_once_with_system_and_user(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """一轮对话只调用一次 llm.complete，且 messages 含 system + user。"""
    llm = FakeLLM(responses=[ChatResponse(content="你好呀")])
    _patch_llm(monkeypatch, llm)
    monkeypatch.setattr("builtins.input", _make_input(["你好", "exit"]))

    main_module.main(["--chat-only"])

    assert len(llm.calls) == 1
    messages = llm.calls[0]
    assert messages[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert messages[1] == {"role": "user", "content": "你好"}

    out = capsys.readouterr().out
    assert "助手> 你好呀" in out
    assert out.strip().endswith("bye")


def test_provider_override_uses_openai_base_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--provider openai 时，create_llm 收到的是 openai 的配置。"""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    llm = FakeLLM()
    captured = _patch_llm(monkeypatch, llm)
    monkeypatch.setattr("builtins.input", _make_input(["exit"]))

    main_module.main(["--provider", "openai", "--chat-only"])

    assert len(captured) == 1
    assert captured[0].resolve_llm() == (
        "sk-test",
        "https://api.openai.com/v1",
        "gpt-4o-mini",
    )


def test_model_override_only_changes_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--model 只临时覆盖当前 provider 的 model，不写回 .env。"""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    llm = FakeLLM()
    captured = _patch_llm(monkeypatch, llm)
    monkeypatch.setattr("builtins.input", _make_input(["exit"]))

    main_module.main(["--model", "deepseek-reasoner", "--chat-only"])

    assert captured[0].resolve_llm() == (
        "sk-test",
        "https://api.deepseek.com/v1",
        "deepseek-reasoner",
    )


def test_llm_error_keeps_loop_alive(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """LLM 抛 LLMError 时不崩溃，打印错误后继续下一轮。"""
    llm = FakeLLM(
        responses=[
            LLMError("连接被拒绝"),
            ChatResponse(content="第二个问题已回答"),
        ]
    )
    _patch_llm(monkeypatch, llm)
    monkeypatch.setattr("builtins.input", _make_input(["第一次", "第二次", "exit"]))

    main_module.main(["--chat-only"])

    out = capsys.readouterr().out
    assert "LLM 调用失败: 连接被拒绝" in out
    assert "助手> 第二个问题已回答" in out
    assert len(llm.calls) == 2
    # 失败的那一轮不进入历史
    assert llm.calls[1][1] == {"role": "user", "content": "第二次"}


def test_reset_command_clears_the_history(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """/reset 清空对话历史，开启新会话。"""
    llm = FakeLLM(
        responses=[ChatResponse(content="第一轮"), ChatResponse(content="第二轮")]
    )
    _patch_llm(monkeypatch, llm)
    monkeypatch.setattr("builtins.input", _make_input(["你好", "/reset", "第二个问题", "exit"]))

    main_module.main(["--chat-only"])

    assert len(llm.calls) == 2
    second_messages = llm.calls[1]
    assert [m.get("role") for m in second_messages] == ["system", "user"]
    assert second_messages[1]["content"] == "第二个问题"

    out = capsys.readouterr().out
    assert "已重置会话" in out


def test_quota_exceeded_is_reported_separately(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """配额超限时单独提示，并指向 /reset。"""
    llm = FakeLLM(
        responses=[
            LLMQuotaExceeded("上下文过大", scope="context", limit=1, used=2),
        ]
    )
    _patch_llm(monkeypatch, llm)
    monkeypatch.setattr("builtins.input", _make_input(["你好", "exit"]))

    main_module.main(["--chat-only"])

    out = capsys.readouterr().out
    assert "配额不足" in out
    assert "/reset" in out
    assert "LLM 调用失败" not in out


def test_check_prints_provider_info(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--check 输出当前 provider、model 与 base_url。"""
    monkeypatch.setenv("LLM_PROVIDER", "qwen")
    monkeypatch.setenv("QWEN_API_KEY", "sk-test")

    main_module.main(["--check"])

    out = capsys.readouterr().out
    assert "LLM provider: qwen" in out
    assert "model: qwen-plus" in out
    assert "base_url: https://dashscope.aliyuncs.com/compatible-mode/v1" in out


def test_check_ping_ok(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--check --ping 在返回内容非空时打印延迟。"""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    llm = FakeLLM(responses=[ChatResponse(content="pong")])
    _patch_llm(monkeypatch, llm)

    main_module.main(["--check", "--ping"])

    out = capsys.readouterr().out
    assert "LLM ping: ok (latency" in out
    assert llm.calls == [[{"role": "user", "content": "ping"}]]


def test_check_ping_failed(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--check --ping 调用失败时打印原因，且不抛出异常。"""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    llm = FakeLLM(responses=[LLMError("连接被拒绝")])
    _patch_llm(monkeypatch, llm)

    main_module.main(["--check", "--ping"])

    out = capsys.readouterr().out
    assert "LLM ping: FAILED: 连接被拒绝" in out


# ---------------------------------------------------------------- 流式输出


def test_chat_streams_deltas_and_backfills_full_text(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """_chat 逐段打印增量；前缀每轮只打一次；历史回填终态完整文本。"""
    llm = FakeLLM(
        responses=[
            [
                ChatDelta(content="你好"),
                ChatDelta(content="呀"),
                ChatStreamEnd(ChatResponse(content="你好呀")),
            ],
            [
                ChatDelta(content="好的"),
                ChatStreamEnd(ChatResponse(content="好的")),
            ],
        ]
    )
    _patch_llm(monkeypatch, llm)
    monkeypatch.setattr("builtins.input", _make_input(["你好", "继续", "exit"]))

    main_module.main(["--chat-only"])

    out = capsys.readouterr().out
    assert "助手> 你好呀\n" in out
    assert "助手> 好的\n" in out
    assert out.count("助手> ") == 2  # 每轮前缀只打一次
    second_messages = llm.calls[1]
    assert second_messages[2] == {"role": "assistant", "content": "你好呀"}
    assert second_messages[3] == {"role": "user", "content": "继续"}


def test_chat_mid_stream_error_closes_line_and_keeps_loop_alive(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """流到一半失败：已打印文本先收行，错误提示另起一行，下一轮仍可对话。"""
    llm = FakeLLM(
        responses=[
            [ChatDelta(content="半截"), LLMError("连接被断开")],
            [
                ChatDelta(content="恢复"),
                ChatStreamEnd(ChatResponse(content="恢复")),
            ],
        ]
    )
    _patch_llm(monkeypatch, llm)
    monkeypatch.setattr("builtins.input", _make_input(["第一次", "第二次", "exit"]))

    main_module.main(["--chat-only"])

    out = capsys.readouterr().out
    assert "助手> 半截\nLLM 调用失败: 连接被断开" in out
    assert "助手> 恢复" in out
    # 失败的那一轮不进入历史
    assert llm.calls[1][1] == {"role": "user", "content": "第二次"}


def test_chat_stream_without_deltas_falls_back_to_terminal_text(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """没有任何增量时按原样打印一行助手回复（不丢空回复兜底）。"""
    llm = FakeLLM(responses=[[ChatStreamEnd(ChatResponse(content="整包回复"))]])
    _patch_llm(monkeypatch, llm)
    monkeypatch.setattr("builtins.input", _make_input(["你好", "exit"]))

    main_module.main(["--chat-only"])

    out = capsys.readouterr().out
    assert "助手> 整包回复\n" in out
    assert out.count("助手> ") == 1