"""main.py 主动中止的 CLI 测试（SIGINT 处理与 _repl 的中止分支）。"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from order_agent import main as main_module
from order_agent.agent import RunOutcome
from order_agent.agent.events import MessageEnd, MessageUpdate
from order_agent.llm.contracts import ChatDelta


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

    async def run(self, user_prompt: str, **kwargs: Any) -> RunOutcome:
        """第一轮模拟被中止，第二轮返回正常答复。"""
        self.prompts.append(user_prompt)
        if not self.aborted:
            self.aborted = True
            return RunOutcome(
                status="aborted", code="ABORTED", text="", abort_reason="ctrl+c"
            )
        return RunOutcome(text="第二轮答复")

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
    """_repl 收到 status="aborted"：打印提示后继续接收下一条输入。"""
    agent = StubAgent()
    monkeypatch.setattr("builtins.input", _make_input(["第一问", "第二问", "exit"]))

    asyncio.run(main_module._repl(agent))  # type: ignore[arg-type]

    out = capsys.readouterr().out
    assert "已中止本轮（ctrl+c）" in out
    assert "助手> 第二轮答复" in out
    assert agent.prompts == ["第一问", "第二问"]


# ---------------------------------------------------------------- 流式输出


class StreamingStubAgent:
    """按脚本发射事件的假 Agent。

    每个脚本项对应一次 run()：(每轮 LLM 的增量片段列表, RunOutcome)。
    """

    def __init__(self, script: list[tuple[list[list[str]], RunOutcome]]) -> None:
        self._script = list(script)
        self.prompts: list[str] = []

    async def run(
        self,
        user_prompt: str,
        *,
        on_event: Any = None,
    ) -> RunOutcome:
        """逐轮发射 message_update 与 assistant 的 message_end，返回预定的 RunOutcome。"""
        self.prompts.append(user_prompt)
        rounds, result = self._script.pop(0)
        for deltas in rounds:
            content = ""
            for delta in deltas:
                content += delta
                if on_event is not None:
                    on_event(
                        MessageUpdate(
                            message={"role": "assistant", "content": content},
                            assistant_message_event=ChatDelta(content=delta),
                        )
                    )
            if on_event is not None:
                on_event(
                    MessageEnd(message={"role": "assistant", "content": content})
                )
        return result

    def abort(self, reason: str = "user") -> bool:
        """模拟中止接口。"""
        return False

    def reset(self) -> None:
        """模拟重置会话。"""
        return None


def test_repl_streams_deltas_once_without_duplicate(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """_repl 流式打印增量文本，不再重复整段打印 result.text。"""
    agent = StreamingStubAgent([([["你好", "呀"]], RunOutcome(text="你好呀"))])
    monkeypatch.setattr("builtins.input", _make_input(["你好", "exit"]))

    asyncio.run(main_module._repl(agent))  # type: ignore[arg-type]

    out = capsys.readouterr().out
    assert "助手> 你好呀\n" in out
    assert out.count("助手> ") == 1
    assert out.count("你好呀") == 1


def test_repl_tool_round_starts_new_prefixed_line_per_llm_round(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """同一轮里多轮 LLM 输出各占一行、各自带一次前缀（收行后复位）。"""
    agent = StreamingStubAgent(
        [([["我先查一下"], ["你在", "朝阳门"]], RunOutcome(text="你在朝阳门"))]
    )
    monkeypatch.setattr("builtins.input", _make_input(["我在哪", "exit"]))

    asyncio.run(main_module._repl(agent))  # type: ignore[arg-type]

    out = capsys.readouterr().out
    assert "助手> 我先查一下\n助手> 你在朝阳门\n" in out
    assert out.count("助手> ") == 2


def test_repl_aborted_partial_text_stays_on_its_line(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """流到一半中止：已打印文本保留且不重复，中止提示从新行开始。"""
    agent = StreamingStubAgent(
        [
            (
                [["说到一半"]],
                RunOutcome(
                    text="说到一半",
                    status="aborted",
                    code="ABORTED",
                    abort_reason="ctrl+c",
                ),
            )
        ]
    )
    monkeypatch.setattr("builtins.input", _make_input(["你好", "exit"]))

    asyncio.run(main_module._repl(agent))  # type: ignore[arg-type]

    out = capsys.readouterr().out
    assert "助手> 说到一半\n\n已中止本轮（ctrl+c）" in out
    assert out.count("说到一半") == 1


def test_repl_max_rounds_message_starts_on_new_line(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """被护栏叫停（stopped）：已流出的中间文本先收行，护栏说明另起一行。"""
    agent = StreamingStubAgent(
        [
            (
                [["查1"]],
                RunOutcome(
                    status="stopped",
                    code="MAX_TURNS_EXCEEDED",
                    message="任务未完成，已达到 12 轮上限",
                ),
            )
        ]
    )
    monkeypatch.setattr("builtins.input", _make_input(["查", "exit"]))

    asyncio.run(main_module._repl(agent))  # type: ignore[arg-type]

    out = capsys.readouterr().out
    assert "助手> 查1\n任务未完成，已达到 12 轮上限\n" in out


def test_stream_printer_prefixes_once_per_round(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """_StreamPrinter：message_update 增量打印、行首补前缀、assistant 收束收行。"""
    printer = main_module._StreamPrinter()
    assert printer.wrote_any is False

    def update(delta: str) -> MessageUpdate:
        """构造一条 assistant 增量事件。"""
        return MessageUpdate(
            message={"role": "assistant", "content": delta},
            assistant_message_event=ChatDelta(content=delta),
        )

    printer.on_event(update("第一"))
    printer.on_event(update("轮"))
    printer.on_event(MessageEnd(message={"role": "assistant", "content": "第一轮"}))
    printer.on_event(update("第二轮"))
    printer.on_event(MessageEnd(message={"role": "assistant", "content": "第二轮"}))
    # 已收行时重复收到 assistant 收束事件不应输出空行
    printer.on_event(MessageEnd(message={"role": "assistant", "content": "第二轮"}))

    assert printer.wrote_any is True
    assert capsys.readouterr().out == "助手> 第一轮\n助手> 第二轮\n"
