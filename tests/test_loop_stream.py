"""AgentLoop 流式事件（on_event 的 message_* 事件）的测试。

用可按脚本产出流式事件的假 LLM，覆盖：
1. 增量文本按序发 message_update、每轮 assistant 流恰收束一次；
2. 工具轮：中间文本先流出、工具执行、次轮文本再流出，历史与 to_assistant_message 同构；
3. 流到一半中止：保留已收部分文本并写入历史；
4. 首块前中止 / 首块前 LLMError：撤回孤儿 user 消息；
5. 流中断（stop_reason="error" 终态）：部分文本落历史，本轮以 error 结束；
   非正常终态（error/length）不执行残留的 tool_calls；
6. LoopGuard 轮次护栏叫停（stopped / MAX_TURNS_EXCEEDED）：每轮都有增量与收束。
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any

import pytest

from order_agent.agent import (
    DEFAULT_SYSTEM_PROMPT,
    AgentEvent,
    AgentHooks,
    AgentLoop,
    AgentLoopOptions,
    LoopGuard,
    MaxRoundsGuard,
    MessageDiscarded,
    MessageEnd,
    MessageUpdate,
    RunOutcome,
)
from order_agent.llm.contracts import (
    ChatDelta,
    ChatResponse,
    ChatStreamEnd,
    Message,
    StreamEvent,
    ToolCallRequest,
)
from order_agent.llm.errors import LLMError, LLMErrorKind
from order_agent.runtime.contracts import ExecutionContext
from order_agent.runtime.executor import ToolRuntime
from order_agent.runtime.registry import ToolRegistry
from order_agent.tools.local import build_local_tools


# ---------------------------------------------------------------- 假 LLM


class StreamLLM:
    """按脚本产出流式事件（或抛异常）的假客户端。"""

    def __init__(self, script: list[Any]) -> None:
        self._script = list(script)
        self.model = "fake-model"
        self.requests: list[dict[str, Any]] = []

    async def complete(
        self,
        messages: Sequence[Message],
        **kwargs: Any,
    ) -> ChatResponse:  # pragma: no cover - 流式路径不走 complete
        """流式路径不应调用 complete。"""
        raise AssertionError("流式路径不应调用 complete")

    async def astream(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        """记录请求参数，按脚本产出事件或抛异常。"""
        self.requests.append(
            {
                "messages": list(messages),
                "tools": tools,
                "tool_choice": tool_choice,
            }
        )
        item = self._script.pop(0)
        if isinstance(item, Exception):
            raise item
        for event in item:
            yield event

    async def aclose(self) -> None:
        """释放资源。"""
        return None


class PartialHangingLLM:
    """吐出半截文本（可选）后挂起，模拟流到一半被中止。"""

    def __init__(self, *, emit_before_hang: bool = True) -> None:
        self.model = "fake-model"
        self.calls = 0
        self.started = asyncio.Event()
        self._emit = emit_before_hang

    async def complete(
        self,
        messages: Sequence[Message],
        **kwargs: Any,
    ) -> ChatResponse:  # pragma: no cover - 流式路径不走 complete
        """流式路径不应调用 complete。"""
        raise AssertionError("流式路径不应调用 complete")

    async def astream(
        self,
        messages: Sequence[Message],
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        """（可选）先吐一段增量，然后挂起直到被取消。"""
        self.calls += 1
        if self._emit:
            yield ChatDelta(content="说到一半")
        self.started.set()
        await asyncio.Event().wait()
        yield ChatStreamEnd(ChatResponse(content="unreachable"))

    async def aclose(self) -> None:
        """释放资源。"""
        return None


# ------------------------------------------------------------ 装配辅助


def _local_runtime() -> ToolRuntime:
    """装配只挂本地工具的运行时。"""
    tools = build_local_tools()
    enabled = {tool.name: True for tool in tools}
    return ToolRuntime(enabled, healthy_dependencies={"local-profile-store"})


def _local_snapshot():
    """构造只挂本地工具的快照。"""
    tools = build_local_tools()
    registry = ToolRegistry()
    for tool in tools:
        registry.register(tool)
    routes = {tool.name: tool.version for tool in tools}
    return registry.snapshot(routes, {name: True for name in routes})


def _context() -> ExecutionContext:
    """构造测试用执行上下文。"""
    return ExecutionContext(
        user_id="cust-1001",
        tenant_id="demo-tenant",
        permissions=frozenset({"profile:read"}),
    )


def _agent(llm: Any, **kwargs: Any) -> AgentLoop:
    """装配一个挂本地工具的 AgentLoop。"""
    kwargs.setdefault("system_prompt", DEFAULT_SYSTEM_PROMPT)
    return AgentLoop(
        llm,
        _local_snapshot(),
        _local_runtime(),
        _context(),
        options=AgentLoopOptions(**kwargs),
    )


# ---------------------------------------------------------------- 用例


class _Recorder:
    """on_event 订阅器：记录事件流，并投影出增量文本与收束次数。

    投影口径：
    - texts：每条 message_update 的增量片段（assistant_message_event.content）；
    - rounds：assistant 流收束一次（message_end 或 message_discarded）计一次。
    """

    def __init__(self) -> None:
        self.events: list[AgentEvent] = []
        self.texts: list[str] = []
        self.rounds = 0

    def __call__(self, event: AgentEvent) -> None:
        """记录事件并更新投影计数。"""
        self.events.append(event)
        if isinstance(event, MessageUpdate):
            self.texts.append(event.assistant_message_event.content)
        elif (
            isinstance(event, (MessageEnd, MessageDiscarded))
            and event.message.get("role") == "assistant"
        ):
            self.rounds += 1


def test_stream_emits_incremental_deltas_and_closes_round_once() -> None:
    """多段增量按序发 message_update；每轮 assistant 流恰收束一次。"""
    llm = StreamLLM(
        [
            [
                ChatDelta(content="您"),
                ChatDelta(content="好"),
                ChatStreamEnd(ChatResponse(content="您好")),
            ]
        ]
    )
    agent = _agent(llm)
    recorder = _Recorder()

    async def scenario() -> RunOutcome:
        return await agent.run("你好", on_event=recorder)

    result = asyncio.run(scenario())

    assert recorder.texts == ["您", "好"]
    assert "".join(recorder.texts) == result.text == "您好"
    assert result.code == "NATURAL_STOP"
    assert recorder.rounds == 1


def test_run_without_events_still_returns_full_text() -> None:
    """不订阅事件时行为与非流式等价：返回最终完整文本。"""
    llm = StreamLLM(
        [
            [
                ChatDelta(content="您"),
                ChatDelta(content="好"),
                ChatStreamEnd(ChatResponse(content="您好")),
            ]
        ]
    )
    agent = _agent(llm)

    result = asyncio.run(agent.run("你好"))

    assert result.text == "您好"
    assert result.code == "NATURAL_STOP"


def test_tool_round_streams_intermediate_text_then_final_reply() -> None:
    """工具轮：中间文本先流出→工具执行→次轮文本再流出；历史含完整文本与 tool_calls。"""
    llm = StreamLLM(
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
    agent = _agent(llm)
    recorder = _Recorder()

    async def scenario() -> RunOutcome:
        return await agent.run("我在哪？", on_event=recorder)

    result = asyncio.run(scenario())

    assert recorder.texts == ["我先查一下", "你在", "朝阳门"]
    assert recorder.rounds == 2
    assert result.text == "你在朝阳门"
    assert len(llm.requests) == 2

    second_messages = llm.requests[1]["messages"]
    assistant = [m for m in second_messages if m.get("role") == "assistant"]
    assert assistant[0]["content"] == "我先查一下"
    assert assistant[0]["tool_calls"] == [
        {
            "id": "call-1",
            "type": "function",
            "function": {
                "name": "local_get_user_location",
                "arguments": "{}",
            },
        }
    ]
    tool_messages = [m for m in second_messages if m.get("role") == "tool"]
    assert len(tool_messages) == 1
    assert tool_messages[0]["tool_call_id"] == "call-1"


def test_abort_mid_stream_keeps_partial_text() -> None:
    """流到一半中止：已收部分文本保留在本轮结果与历史中（assistant 消息）。"""
    llm = PartialHangingLLM()
    agent = _agent(llm)
    recorder = _Recorder()

    async def scenario() -> RunOutcome:
        task = asyncio.ensure_future(agent.run("你好", on_event=recorder))
        await asyncio.wait_for(llm.started.wait(), timeout=1.0)
        assert agent.abort("ui") is True
        return await asyncio.wait_for(task, timeout=2.0)

    result = asyncio.run(scenario())

    assert result.status == "aborted"
    assert result.code == "ABORTED"
    assert result.abort_reason == "ui"
    assert result.text == "说到一半"
    assert recorder.texts == ["说到一半"]
    assert recorder.rounds == 1
    assert not any(isinstance(e, MessageDiscarded) for e in recorder.events)
    assert [m.get("role") for m in agent.messages] == [
        "system",
        "user",
        "assistant",
    ]
    assert agent.messages[-1]["content"] == "说到一半"
    assert llm.calls == 1


def test_abort_before_first_delta_rolls_back_user_message() -> None:
    """首块增量前中止：没有部分文本，撤回孤儿 user 消息。"""
    llm = PartialHangingLLM(emit_before_hang=False)
    agent = _agent(llm)
    recorder = _Recorder()

    async def scenario() -> RunOutcome:
        task = asyncio.ensure_future(agent.run("你好", on_event=recorder))
        await asyncio.wait_for(llm.started.wait(), timeout=1.0)
        assert agent.abort("ui") is True
        return await asyncio.wait_for(task, timeout=2.0)

    result = asyncio.run(scenario())

    assert result.status == "aborted"
    assert result.code == "ABORTED"
    assert result.text == ""
    assert recorder.texts == []
    assert recorder.rounds == 1
    assert [m.get("role") for m in agent.messages] == ["system"]


def test_llm_error_before_first_delta_raises_and_rolls_back() -> None:
    """首块前抛 LLMError：异常上抛、user 消息撤回、assistant 流照样收束一次。"""
    llm = StreamLLM([LLMError("凭证无效", kind=LLMErrorKind.AUTH)])
    agent = _agent(llm)
    recorder = _Recorder()

    async def scenario() -> RunOutcome:
        return await agent.run("你好", on_event=recorder)

    with pytest.raises(LLMError, match="凭证无效"):
        asyncio.run(scenario())

    assert recorder.texts == []
    assert recorder.rounds == 1
    assert [m.get("role") for m in agent.messages] == ["system"]


def test_stream_error_terminal_keeps_partial_text_in_history() -> None:
    """流中断（error 终态）：本轮以 stop_reason="error" 结束，历史保留部分文本。"""
    llm = StreamLLM(
        [
            [
                ChatDelta(content="部分"),
                ChatStreamEnd(
                    ChatResponse(
                        content="部分",
                        stop_reason="error",
                        raw={"error": "断流"},
                    )
                ),
            ]
        ]
    )
    agent = _agent(llm)
    recorder = _Recorder()

    result = asyncio.run(agent.run("你好", on_event=recorder))

    assert result.status == "failed"
    assert result.code == "LLM_ERROR"
    assert result.text == "部分"
    assert recorder.texts == ["部分"]
    assert [m.get("role") for m in agent.messages] == [
        "system",
        "user",
        "assistant",
    ]
    assert agent.messages[-1]["content"] == "部分"


@pytest.mark.parametrize(
    ("stop_reason", "expected_code"),
    [("length", "OUTPUT_TRUNCATED"), ("error", "LLM_ERROR")],
)
def test_abnormal_terminal_discards_tool_calls_without_executing(
    stop_reason: str,
    expected_code: str,
) -> None:
    """非正常终态（截断/断流）：不执行残留的 tool_calls，历史只留文本并报对应结束码。"""
    llm = StreamLLM(
        [
            [
                ChatDelta(content="说到一半"),
                ChatStreamEnd(
                    ChatResponse(
                        content="说到一半",
                        stop_reason=stop_reason,
                        tool_calls=(
                            ToolCallRequest(
                                id="call-cut",
                                name="local_get_user_location",
                                arguments="{}",
                            ),
                        ),
                    )
                ),
            ]
        ]
    )
    agent = _agent(llm)

    result = asyncio.run(agent.run("查一下"))

    assert result.status == "failed"
    assert result.code == expected_code
    assert result.text == "说到一半"
    # 没有进入分发与下一轮：只请求了模型一次
    assert len(llm.requests) == 1
    assert [m.get("role") for m in agent.messages] == [
        "system",
        "user",
        "assistant",
    ]
    assert agent.messages[-1] == {"role": "assistant", "content": "说到一半"}


def test_max_rounds_streams_each_round_and_reports_max_rounds() -> None:
    """耗尽 max_rounds：每轮增量都流出、每轮收束一次，护栏叫停报 MAX_TURNS_EXCEEDED。"""
    llm = StreamLLM(
        [
            [
                ChatDelta(content="查1"),
                ChatStreamEnd(
                    ChatResponse(
                        content="查1",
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
                ChatDelta(content="查2"),
                ChatStreamEnd(
                    ChatResponse(
                        content="查2",
                        tool_calls=(
                            ToolCallRequest(
                                id="call-2",
                                name="local_get_user_location",
                                arguments="{}",
                            ),
                        ),
                    )
                ),
            ],
        ]
    )
    guard = LoopGuard([MaxRoundsGuard(2)])
    agent = _agent(
        llm,
        hooks=AgentHooks(finish_turn=guard.after_turn, finalize=guard.finalize),
    )
    recorder = _Recorder()

    result = asyncio.run(agent.run("查一下", on_event=recorder))

    assert result.status == "stopped"
    assert result.code == "MAX_TURNS_EXCEEDED"
    assert result.completed is False
    assert result.artifact is None
    assert result.text == ""
    assert result.message == "任务未完成，已达到 2 轮上限"
    assert recorder.texts == ["查1", "查2"]
    assert recorder.rounds == 2
