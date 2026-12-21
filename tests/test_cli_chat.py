"""main.py 纯对话模式（--chat-only）的 CLI 测试。

全部 mock 掉 llm.chat，不联网。
"""

from __future__ import annotations

from typing import Any

import pytest

from order_agent import main as main_module
from order_agent.agent.prompts import SYSTEM_PROMPT
from order_agent.config import Settings
from order_agent.llm import ChatResponse, LLMError


class FakeLLM:
    """记录调用参数的假 LLM。"""

    def __init__(self, responses: list[Any] | None = None) -> None:
        self.calls: list[list[dict[str, Any]]] = []
        self.closed = False
        self._responses = list(responses or [])

    @property
    def model(self) -> str:
        return "fake-model"

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> ChatResponse:
        """按预设顺序返回响应；预设里放异常则抛出。"""
        self.calls.append(messages)
        if not self._responses:
            return ChatResponse(content="默认回复")
        result = self._responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    def close(self) -> None:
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

    def fake_create_llm(settings: Settings) -> FakeLLM:
        captured.append(settings)
        return llm

    monkeypatch.setattr(main_module, "create_llm", fake_create_llm)
    return captured


def test_chat_calls_llm_once_with_system_and_user(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """一轮对话只调用一次 llm.chat，且 messages 含 system + user。"""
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