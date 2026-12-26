"""AgentLoop 事件集成（on_event）的测试。

用可按脚本产出流式事件的假 LLM，覆盖：
1. 纯文本回复：完整事件序列（agent / turn / message）；
2. 工具轮：tool_execution_start/end 成对，tool 消息发 message_start/end；
3. 审批/确认：approval_requested/resolved（granted / denied / pending）嵌套在工具生命周期内；
4. 参数非法的工具调用：tool_call_invalid 事件与 tool 回执消息事件；
5. 中止：有部分文本发 message_end，无部分文本发 message_discarded（assistant 与 user）；
6. LLMError：assistant/user 消息发 message_discarded，turn_end / agent_end 记录错误后原样上抛；
7. 非正常终态（length）：turn_end 与 message_end 保留 stop_reason，不执行 tool_calls；
8. 生命周期不变量：agent_start/end 恰好一对、turn_start/end 成对、tool_execution_start/end 成对；
9. 订阅器抛异常只记日志，不影响主循环。
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any

import pytest

from order_agent.agent import (
    AgentEnd,
    AgentEvent,
    AgentLoop,
    AgentLoopOptions,
    AgentStart,
    DEFAULT_SYSTEM_PROMPT,
    ApprovalRequested,
    ApprovalResolved,
    MessageDiscarded,
    MessageEnd,
    MessageStart,
    MessageUpdate,
    RunOutcome,
    ToolCallInvalid,
    ToolExecutionEnd,
    ToolExecutionStart,
    TurnEnd,
    TurnStart,
)
from order_agent.approvals import ApprovalPending
from order_agent.llm.contracts import (
    ChatDelta,
    ChatResponse,
    ChatStreamEnd,
    Message,
    StreamEvent,
    ToolCallRequest,
)
from order_agent.llm.errors import LLMError, LLMErrorKind
from order_agent.runtime.contracts import (
    EmptyInput,
    ExecutionContext,
    McpToolOutput,
)
from order_agent.runtime.executor import ToolRuntime
from order_agent.runtime.policy import ToolPolicy
from order_agent.runtime.registry import ToolDefinition, ToolRegistry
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


class RecordingHandler:
    """记录调用次数、直接成功返回的测试处理器。"""

    def __init__(self) -> None:
        self.calls = 0

    async def __call__(
        self,
        params: Mapping[str, Any],
        context: ExecutionContext,
    ) -> Mapping[str, Any]:
        """返回满足 McpToolOutput 的结果。"""
        self.calls += 1
        return {"ok": True, "data": {"done": True}}


# ------------------------------------------------------------ 装配辅助


def _local_runtime() -> ToolRuntime:
    """装配只挂本地工具的运行时。"""
    tools = build_local_tools()
    enabled = {tool.name: True for tool in tools}
    return ToolRuntime(enabled, healthy_dependencies={"local-profile-store"})


def _local_snapshot() -> Any:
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


def _approval_agent(
    llm: Any,
    *,
    effect: str = "write",
    approver: Any = None,
    confirmer: Any = None,
) -> tuple[AgentLoop, RecordingHandler]:
    """装配一个只挂审批测试工具的 AgentLoop。"""
    handler = RecordingHandler()
    tool = ToolDefinition(
        name="local_write_demo",
        version="1.0.0",
        description="测试审批工具",
        input_model=EmptyInput,
        output_model=McpToolOutput,
        handler=handler,
        policy=ToolPolicy(
            effect=effect,
            risk="medium",
            permission="demo:write",
            timeout_s=5.0,
        ),
        source="local",
    )
    registry = ToolRegistry()
    registry.register(tool)
    snapshot = registry.snapshot({tool.name: tool.version}, {tool.name: True})
    runtime = ToolRuntime({tool.name: True}, healthy_dependencies=set())
    context = ExecutionContext(
        user_id="u-1",
        tenant_id="t-1",
        permissions=frozenset({"demo:write"}),
    )
    agent = AgentLoop(
        llm,
        snapshot,
        runtime,
        context,
        options=AgentLoopOptions(
            system_prompt=DEFAULT_SYSTEM_PROMPT,
            approver=approver,
            confirmer=confirmer,
        ),
    )
    return agent, handler


def _write_tool_script(final_text: str) -> list[Any]:
    """构造两轮脚本：第一轮调 local_write_demo，第二轮文本收尾。"""
    return [
        [
            ChatStreamEnd(
                ChatResponse(
                    content=None,
                    tool_calls=(
                        ToolCallRequest(
                            id="c-write",
                            name="local_write_demo",
                            arguments="{}",
                        ),
                    ),
                )
            )
        ],
        [
            ChatDelta(content=final_text),
            ChatStreamEnd(ChatResponse(content=final_text)),
        ],
    ]


def _types(events: list[AgentEvent]) -> list[str]:
    """取事件类型序列，便于断言顺序。"""
    return [event.type for event in events]


def _assert_lifecycle_pairs(events: list[AgentEvent]) -> None:
    """校验事件骨架成对：agent 一对、turn 成对、tool_execution 成对。"""
    assert isinstance(events[0], AgentStart)
    assert isinstance(events[-1], AgentEnd)
    assert sum(isinstance(e, AgentStart) for e in events) == 1
    assert sum(isinstance(e, AgentEnd) for e in events) == 1

    open_turns: list[int] = []
    for event in events:
        if isinstance(event, TurnStart):
            open_turns.append(event.round_no)
        elif isinstance(event, TurnEnd):
            assert open_turns and open_turns[-1] == event.round_no
            open_turns.pop()
    assert not open_turns

    open_tools: list[str] = []
    for event in events:
        if isinstance(event, ToolExecutionStart):
            open_tools.append(event.tool_call_id)
        elif isinstance(event, ToolExecutionEnd):
            assert event.tool_call_id in open_tools
            open_tools.remove(event.tool_call_id)
    assert not open_tools

    started_roles: list[str] = []
    for event in events:
        if isinstance(event, MessageStart):
            started_roles.append(event.message["role"])
        elif isinstance(event, (MessageEnd, MessageDiscarded)):
            assert event.message["role"] in started_roles


# ---------------------------------------------------------------- 用例


def test_text_reply_emits_full_event_sequence() -> None:
    """纯文本回复：agent / turn / message 事件完整有序。"""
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
    events: list[AgentEvent] = []

    result = asyncio.run(agent.run("你好", on_event=events.append))

    assert _types(events) == [
        "agent_start",
        "message_start",  # user
        "message_end",  # user
        "turn_start",
        "message_start",  # assistant 占位
        "message_update",
        "message_update",
        "message_end",  # assistant
        "turn_end",
        "agent_end",
    ]
    _assert_lifecycle_pairs(events)

    user_start, user_end = events[1], events[2]
    assert isinstance(user_start, MessageStart)
    assert isinstance(user_end, MessageEnd)
    assert user_start.message == {"role": "user", "content": "你好"}
    assert user_end.message == {"role": "user", "content": "你好"}
    assert user_end.response is None

    updates = [e for e in events if isinstance(e, MessageUpdate)]
    assert [u.message["content"] for u in updates] == ["您", "您好"]
    assert [u.assistant_message_event.content for u in updates] == ["您", "好"]

    turn_start = events[3]
    assert isinstance(turn_start, TurnStart)
    assert turn_start.round_no == 1

    assistant_end = next(
        e
        for e in events
        if isinstance(e, MessageEnd) and e.message["role"] == "assistant"
    )
    assert assistant_end.message == {"role": "assistant", "content": "您好"}
    assert assistant_end.response is not None
    assert assistant_end.response.content == "您好"

    turn_end = events[8]
    assert isinstance(turn_end, TurnEnd)
    assert turn_end.round_no == 1
    assert turn_end.stop_reason == "stop"
    assert turn_end.tool_results == ()
    assert turn_end.message == {"role": "assistant", "content": "您好"}

    agent_end = events[-1]
    assert isinstance(agent_end, AgentEnd)
    assert agent_end.outcome is result
    assert agent_end.outcome.status == "completed"
    assert agent_end.outcome.code == "NATURAL_STOP"
    assert agent_end.outcome.completed is False
    assert agent_end.outcome.artifact is None
    assert agent_end.outcome.abort_reason is None
    assert agent_end.outcome.text == "您好"
    assert [m["role"] for m in agent_end.messages] == [
        "system",
        "user",
        "assistant",
    ]

    # 严格模式：自然停不算完成（completed=False）
    assert result.status == "completed"
    assert result.code == "NATURAL_STOP"
    assert result.completed is False
    assert result.text == "您好"


def test_tool_round_emits_message_and_tool_execution_events() -> None:
    """工具轮：工具执行事件成对，tool 消息发 message_start/end，两轮 turn 成对。"""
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
    events: list[AgentEvent] = []

    result = asyncio.run(agent.run("我在哪？", on_event=events.append))

    assert _types(events) == [
        "agent_start",
        "message_start",  # user
        "message_end",  # user
        "turn_start",  # 1
        "message_start",  # assistant
        "message_update",
        "message_end",  # assistant
        "tool_execution_start",
        "tool_execution_end",
        "message_start",  # tool
        "message_end",  # tool
        "turn_end",  # 1
        "turn_start",  # 2
        "message_start",  # assistant
        "message_update",
        "message_update",
        "message_end",  # assistant
        "turn_end",  # 2
        "agent_end",
    ]
    _assert_lifecycle_pairs(events)

    tool_start = next(e for e in events if isinstance(e, ToolExecutionStart))
    assert tool_start.tool_call_id == "call-1"
    assert tool_start.tool_name == "local_get_user_location"
    assert tool_start.args == {}

    tool_end = next(e for e in events if isinstance(e, ToolExecutionEnd))
    assert tool_end.tool_call_id == "call-1"
    assert tool_end.tool_name == "local_get_user_location"
    assert tool_end.is_error is False
    assert tool_end.result.is_error is False

    tool_message_start = next(
        e
        for e in events
        if isinstance(e, MessageStart) and e.message["role"] == "tool"
    )
    assert tool_message_start.message["tool_call_id"] == "call-1"
    tool_message_end = next(
        e
        for e in events
        if isinstance(e, MessageEnd) and e.message["role"] == "tool"
    )
    assert tool_message_end.message["tool_call_id"] == "call-1"

    turn_ends = [e for e in events if isinstance(e, TurnEnd)]
    assert [t.round_no for t in turn_ends] == [1, 2]
    assert turn_ends[0].stop_reason == "stop"
    assert len(turn_ends[0].tool_results) == 1
    assert turn_ends[0].message is not None
    assert turn_ends[0].message["tool_calls"][0]["id"] == "call-1"
    assert turn_ends[1].tool_results == ()
    assert turn_ends[1].message == {
        "role": "assistant",
        "content": "你在朝阳门",
    }

    agent_end = events[-1]
    assert isinstance(agent_end, AgentEnd)
    assert agent_end.outcome.text == "你在朝阳门"
    assert [m["role"] for m in agent_end.messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert result.text == "你在朝阳门"
    assert result.code == "NATURAL_STOP"
    assert result.completed is False


def test_approval_grant_emits_request_and_resolved_events() -> None:
    """审批放行：approval_requested/resolved(granted) 嵌套在工具执行事件之间。"""
    llm = StreamLLM(_write_tool_script("已完成"))
    agent, handler = _approval_agent(llm, approver=lambda call, tool: True)
    events: list[AgentEvent] = []

    result = asyncio.run(agent.run("写入", on_event=events.append))

    _assert_lifecycle_pairs(events)
    types = _types(events)
    assert (
        types.index("tool_execution_start")
        < types.index("approval_requested")
        < types.index("approval_resolved")
        < types.index("tool_execution_end")
    )

    requested = next(e for e in events if isinstance(e, ApprovalRequested))
    assert requested.tool_call_id == "c-write"
    assert requested.tool_name == "local_write_demo"
    assert requested.args == {}
    assert requested.channels == ("approval",)
    assert requested.risk == "medium"
    assert requested.effect == "write"

    resolved = next(e for e in events if isinstance(e, ApprovalResolved))
    assert resolved.tool_call_id == "c-write"
    assert resolved.outcome == "granted"

    tool_end = next(e for e in events if isinstance(e, ToolExecutionEnd))
    assert tool_end.is_error is False
    assert handler.calls == 1
    assert result.text == "已完成"
    assert result.code == "NATURAL_STOP"


def test_approval_denied_emits_resolved_denied_and_tool_error() -> None:
    """审批拒绝：approval_resolved(denied)，工具回执为 APPROVAL_REQUIRED，handler 不执行。"""
    llm = StreamLLM(_write_tool_script("好的，已取消"))
    agent, handler = _approval_agent(llm, approver=lambda call, tool: False)
    events: list[AgentEvent] = []

    result = asyncio.run(agent.run("写入", on_event=events.append))

    _assert_lifecycle_pairs(events)
    resolved = next(e for e in events if isinstance(e, ApprovalResolved))
    assert resolved.outcome == "denied"

    tool_end = next(e for e in events if isinstance(e, ToolExecutionEnd))
    assert tool_end.is_error is True
    assert tool_end.result.error is not None
    assert tool_end.result.error.code == "APPROVAL_REQUIRED"

    assert handler.calls == 0
    assert result.text == "好的，已取消"
    assert result.code == "NATURAL_STOP"


def test_commit_tool_approval_channels_include_both() -> None:
    """commit 类工具同时需要审批与确认：channels 按固定顺序包含两条通道。"""
    llm = StreamLLM(_write_tool_script("已提交"))
    agent, handler = _approval_agent(
        llm,
        effect="commit",
        confirmer=lambda call, tool: True,
    )
    events: list[AgentEvent] = []

    result = asyncio.run(agent.run("提交", on_event=events.append))

    _assert_lifecycle_pairs(events)
    requested = next(e for e in events if isinstance(e, ApprovalRequested))
    assert requested.channels == ("approval", "confirmation")
    assert requested.effect == "commit"
    resolved = next(e for e in events if isinstance(e, ApprovalResolved))
    assert resolved.outcome == "granted"
    assert handler.calls == 1
    assert result.text == "已提交"


def test_approval_pending_emits_resolved_pending() -> None:
    """异步审批挂起：approval_resolved(pending)，工具回执为 APPROVAL_PENDING，handler 不执行。"""

    def pending_approver(call: Any, tool: ToolDefinition) -> bool:
        """模拟异步审批器：落库后抛 ApprovalPending。"""
        raise ApprovalPending("rec-1", tool.name)

    llm = StreamLLM(_write_tool_script("已提交审批，请稍后确认"))
    agent, handler = _approval_agent(llm, approver=pending_approver)
    events: list[AgentEvent] = []

    result = asyncio.run(agent.run("写入", on_event=events.append))

    _assert_lifecycle_pairs(events)
    resolved = next(e for e in events if isinstance(e, ApprovalResolved))
    assert resolved.outcome == "pending"

    tool_end = next(e for e in events if isinstance(e, ToolExecutionEnd))
    assert tool_end.is_error is True
    assert tool_end.result.error is not None
    assert tool_end.result.error.code == "APPROVAL_PENDING"

    assert handler.calls == 0
    assert result.text == "已提交审批，请稍后确认"
    assert result.code == "NATURAL_STOP"


def test_invalid_tool_call_emits_tool_call_invalid_and_receipt_events() -> None:
    """参数非法的工具调用：发 tool_call_invalid 与 tool 回执消息事件，不进入工具执行。"""
    llm = StreamLLM(
        [
            [
                ChatStreamEnd(
                    ChatResponse(
                        content=None,
                        tool_calls=(
                            ToolCallRequest(
                                id="c-bad",
                                name="local_get_user_location",
                                arguments="{not json",
                            ),
                        ),
                    )
                )
            ],
            [
                ChatDelta(content="我重新问一下"),
                ChatStreamEnd(ChatResponse(content="我重新问一下")),
            ],
        ]
    )
    agent = _agent(llm)
    events: list[AgentEvent] = []

    result = asyncio.run(agent.run("查一下", on_event=events.append))

    _assert_lifecycle_pairs(events)
    assert not any(isinstance(e, ToolExecutionStart) for e in events)
    assert not any(isinstance(e, ToolExecutionEnd) for e in events)

    invalid = next(e for e in events if isinstance(e, ToolCallInvalid))
    assert invalid.tool_call_id == "c-bad"
    assert invalid.tool_name == "local_get_user_location"
    assert invalid.message == "工具参数不是合法 JSON 对象"

    tool_messages = [
        e.message
        for e in events
        if isinstance(e, MessageEnd) and e.message["role"] == "tool"
    ]
    assert len(tool_messages) == 1
    assert tool_messages[0]["tool_call_id"] == "c-bad"
    assert "INVALID_ARGUMENT" in tool_messages[0]["content"]

    turn_end = next(e for e in events if isinstance(e, TurnEnd))
    assert turn_end.round_no == 1
    assert turn_end.tool_results == ()
    assert result.text == "我重新问一下"
    assert result.code == "NATURAL_STOP"


def test_llm_error_closes_events_and_reraises() -> None:
    """LLMError：assistant 流与 user 消息均发 message_discarded，turn_end/agent_end 带错误。"""
    llm = StreamLLM([LLMError("凭证无效", kind=LLMErrorKind.AUTH)])
    agent = _agent(llm)
    events: list[AgentEvent] = []

    async def scenario() -> RunOutcome:
        return await agent.run("你好", on_event=events.append)

    with pytest.raises(LLMError, match="凭证无效"):
        asyncio.run(scenario())

    assert _types(events) == [
        "agent_start",
        "message_start",  # user
        "message_end",  # user
        "turn_start",
        "message_start",  # assistant 占位
        "message_discarded",  # assistant
        "message_discarded",  # user 回滚
        "turn_end",
        "agent_end",
    ]
    _assert_lifecycle_pairs(events)

    discarded = [e for e in events if isinstance(e, MessageDiscarded)]
    assert [d.message["role"] for d in discarded] == ["assistant", "user"]
    assert [d.reason for d in discarded] == ["llm_error", "llm_error"]

    turn_end = next(e for e in events if isinstance(e, TurnEnd))
    assert turn_end.stop_reason == "error"
    assert turn_end.error == "凭证无效"
    assert turn_end.message is None

    agent_end = events[-1]
    assert isinstance(agent_end, AgentEnd)
    assert agent_end.outcome.status == "failed"
    assert agent_end.outcome.code == "LLM_ERROR"
    assert agent_end.outcome.message == "凭证无效"
    assert agent_end.outcome.text == ""
    assert [m["role"] for m in agent_end.messages] == ["system"]


def test_abort_before_first_delta_emits_discarded_events() -> None:
    """首块前中止：assistant 流与 user 消息均发 message_discarded，turn_end.message 为空。"""
    llm = PartialHangingLLM(emit_before_hang=False)
    agent = _agent(llm)
    events: list[AgentEvent] = []

    async def scenario() -> RunOutcome:
        task = asyncio.ensure_future(agent.run("你好", on_event=events.append))
        await asyncio.wait_for(llm.started.wait(), timeout=1.0)
        assert agent.abort("ui") is True
        return await asyncio.wait_for(task, timeout=2.0)

    result = asyncio.run(scenario())

    assert _types(events) == [
        "agent_start",
        "message_start",  # user
        "message_end",  # user
        "turn_start",
        "message_start",  # assistant 占位
        "message_discarded",  # assistant
        "message_discarded",  # user 回滚
        "turn_end",
        "agent_end",
    ]
    _assert_lifecycle_pairs(events)

    discarded = [e for e in events if isinstance(e, MessageDiscarded)]
    assert [d.message["role"] for d in discarded] == ["assistant", "user"]
    assert [d.reason for d in discarded] == ["aborted", "aborted"]

    turn_end = next(e for e in events if isinstance(e, TurnEnd))
    assert turn_end.stop_reason == "aborted"
    assert turn_end.message is None

    agent_end = events[-1]
    assert isinstance(agent_end, AgentEnd)
    assert agent_end.outcome.status == "aborted"
    assert agent_end.outcome.code == "ABORTED"
    assert agent_end.outcome.abort_reason == "ui"
    assert agent_end.outcome.text == ""
    assert [m["role"] for m in agent_end.messages] == ["system"]

    assert result.status == "aborted"
    assert result.code == "ABORTED"
    assert result.abort_reason == "ui"
    assert result.text == ""


def test_abort_with_partial_text_emits_message_end_not_discarded() -> None:
    """有部分文本时中止：assistant 走 message_end 并写入历史，不发 message_discarded。"""
    llm = PartialHangingLLM()
    agent = _agent(llm)
    events: list[AgentEvent] = []

    async def scenario() -> RunOutcome:
        task = asyncio.ensure_future(agent.run("你好", on_event=events.append))
        await asyncio.wait_for(llm.started.wait(), timeout=1.0)
        assert agent.abort("ui") is True
        return await asyncio.wait_for(task, timeout=2.0)

    result = asyncio.run(scenario())

    _assert_lifecycle_pairs(events)
    assert not any(isinstance(e, MessageDiscarded) for e in events)

    updates = [e for e in events if isinstance(e, MessageUpdate)]
    assert [u.message["content"] for u in updates] == ["说到一半"]

    assistant_end = next(
        e
        for e in events
        if isinstance(e, MessageEnd) and e.message["role"] == "assistant"
    )
    assert assistant_end.message == {"role": "assistant", "content": "说到一半"}
    assert assistant_end.response is not None
    assert assistant_end.response.stop_reason == "aborted"

    turn_end = next(e for e in events if isinstance(e, TurnEnd))
    assert turn_end.stop_reason == "aborted"
    assert turn_end.message == {"role": "assistant", "content": "说到一半"}

    agent_end = events[-1]
    assert isinstance(agent_end, AgentEnd)
    assert agent_end.outcome.status == "aborted"
    assert agent_end.outcome.code == "ABORTED"
    assert agent_end.outcome.abort_reason == "ui"
    assert agent_end.outcome.text == "说到一半"
    assert [m["role"] for m in agent_end.messages] == [
        "system",
        "user",
        "assistant",
    ]

    assert result.status == "aborted"
    assert result.code == "ABORTED"
    assert result.abort_reason == "ui"
    assert result.text == "说到一半"


def test_abnormal_terminal_emits_turn_end_with_length_and_no_tool_events() -> None:
    """非正常终态（length）：message_end 保留终态响应，turn_end 报 length，不执行残留 tool_calls。"""
    llm = StreamLLM(
        [
            [
                ChatDelta(content="说到一半"),
                ChatStreamEnd(
                    ChatResponse(
                        content="说到一半",
                        stop_reason="length",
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
    events: list[AgentEvent] = []

    result = asyncio.run(agent.run("查一下", on_event=events.append))

    assert _types(events) == [
        "agent_start",
        "message_start",  # user
        "message_end",  # user
        "turn_start",
        "message_start",  # assistant
        "message_update",
        "message_end",  # assistant
        "turn_end",
        "agent_end",
    ]
    _assert_lifecycle_pairs(events)
    assert not any(isinstance(e, ToolExecutionStart) for e in events)

    assistant_end = next(
        e
        for e in events
        if isinstance(e, MessageEnd) and e.message["role"] == "assistant"
    )
    assert assistant_end.response is not None
    assert assistant_end.response.stop_reason == "length"
    # 非正常终态：截断的 tool_calls 不写进历史
    assert "tool_calls" not in assistant_end.message

    turn_end = next(e for e in events if isinstance(e, TurnEnd))
    assert turn_end.stop_reason == "length"
    assert turn_end.message == {"role": "assistant", "content": "说到一半"}

    agent_end = events[-1]
    assert isinstance(agent_end, AgentEnd)
    assert agent_end.outcome.status == "failed"
    assert agent_end.outcome.code == "OUTPUT_TRUNCATED"
    assert agent_end.outcome.text == "说到一半"
    assert result.status == "failed"
    assert result.code == "OUTPUT_TRUNCATED"
    assert result.text == "说到一半"


def test_listener_exception_is_isolated_from_loop(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """订阅器抛异常只记日志：主循环与结果都不受影响。"""
    llm = StreamLLM(
        [
            [
                ChatDelta(content="ok"),
                ChatStreamEnd(ChatResponse(content="ok")),
            ]
        ]
    )
    agent = _agent(llm)
    seen: list[str] = []

    def bad_listener(event: AgentEvent) -> None:
        seen.append(event.type)
        raise RuntimeError("listener boom")

    with caplog.at_level(logging.ERROR, logger="order_agent.agent.emitter"):
        result = asyncio.run(agent.run("你好", on_event=bad_listener))

    assert result.text == "ok"
    assert result.code == "NATURAL_STOP"
    assert seen[0] == "agent_start"
    assert seen[-1] == "agent_end"
    assert "agent event listener failed" in caplog.text
