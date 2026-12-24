"""main.py 主动中止的 CLI 测试（SIGINT 处理与 _repl 的中止分支）。"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from order_agent import main as main_module
from order_agent.agent.loop import TurnResult


def _make_input(answers: list[str]) -> Any:
    """构造一个按顺序返回答案的 input 替身。"""
    iterator = iter(answers)

    def fake_input(prompt: str = "") -> str:
        try:
            return next(iterator)
        except StopIteration:
            raise EOFError from None

    return fake_input


def test_sigint_handler_aborts_active_turn() -> None:
    """运行中按 Ctrl+C：信号处理器立即发出中止信号。"""
    aborted: list[str] = []
    handler = main_module._make_sigint_handler(
        lambda reason: aborted.append(reason) or True,
        lambda: True,
        lambda: False,
    )
    handler(2, None)

    assert aborted == ["ctrl+c"]


def test_sigint_handler_interrupts_prompting_input() -> None:
    """审批提示阻塞期按 Ctrl+C：既中止本轮，又抛 KeyboardInterrupt 打断 input。"""
    aborted: list[str] = []
    handler = main_module._make_sigint_handler(
        lambda reason: aborted.append(reason) or True,
        lambda: True,
        lambda: True,
    )
    with pytest.raises(KeyboardInterrupt):
        handler(2, None)

    assert aborted == ["ctrl+c"]


def test_sigint_handler_raises_when_idle() -> None:
    """空闲（等待输入）时按 Ctrl+C：保持 KeyboardInterrupt 退出语义。"""
    handler = main_module._make_sigint_handler(
        lambda reason: True, lambda: False, lambda: False
    )
    with pytest.raises(KeyboardInterrupt):
        handler(2, None)


class StubAgent:
    """_repl 用的假 Agent：第一轮被中止，第二轮正常回复。"""

    def __init__(self) -> None:
        self.prompts: list[str] = []
        self.aborted = False

    async def run(self, user_prompt: str) -> TurnResult:
        """第一轮模拟被中止，第二轮返回正常答复。"""
        self.prompts.append(user_prompt)
        if not self.aborted:
            self.aborted = True
            return TurnResult(
                text="", stop_reason="aborted", abort_reason="ctrl+c"
            )
        return TurnResult(text="第二轮答复")

    def abort(self, reason: str = "user") -> bool:
        """模拟中止接口。"""
        return False

    def reset(self) -> None:
        """模拟重置会话。"""
        return None


def test_repl_reports_abort_and_keeps_session_alive(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """_repl 收到 stop_reason="aborted"：打印提示后继续接收下一条输入。"""
    agent = StubAgent()
    monkeypatch.setattr("builtins.input", _make_input(["第一问", "第二问", "exit"]))

    asyncio.run(main_module._repl(agent))  # type: ignore[arg-type]

    out = capsys.readouterr().out
    assert "已中止本轮（ctrl+c）" in out
    assert "助手> 第二轮答复" in out
    assert agent.prompts == ["第一问", "第二问"]
