"""AgentLoop 主动中止的测试（mock LLM，不联网）。

覆盖点：
1. 工具执行中中止：在飞 handler 被及时中断，其余 tool_call 补 ABORTED 回执，
   本轮以 RunOutcome(status="aborted") 结束，历史中 assistant tool_calls
   与 tool 回执仍成对；
2. 中止后下一轮可以继续，历史成对可发给模型；
3. ABORTED 不计入同参重调预算；
4. 等待 LLM 期间中止：撤掉本轮 user 消息，不留孤儿；
5. 审批回调里触发中止：handler 不执行，同样以 status="aborted" 结束；
6. 跨线程调用 abort() 有效；空闲时 abort() 返回 False；
7. LLM 响应自带 stop_reason="aborted" 且带部分文本：保留为 assistant 消息。
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any

import pytest

from order_agent.agent import (
    DEFAULT_SYSTEM_PROMPT,
    AgentLoop,
    AgentLoopOptions,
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
from order_agent.runtime.contracts import (
    EmptyInput,
    ExecutionContext,
    McpToolOutput,
)
from order_agent.runtime.executor import ToolRuntime
from order_agent.runtime.policy import ToolPolicy
from order_agent.runtime.registry import ToolDefinition, ToolRegistry


class FakeLLM:
    """实现 LLMProvider 协议的假客户端。"""

    def __init__(self, responses: list[ChatResponse]) -> None:
        self._responses = list(responses)
        self.model = "fake-model"
        self.requests: list[dict[str, Any]] = []

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> ChatResponse:
        """按预设顺序返回响应并记录请求。"""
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
        """按预设顺序以流式事件返回响应并记录请求。"""
        self.requests.append(
            {
                "messages": list(messages),
                "tools": tools,
                "tool_choice": tool_choice,
            }
        )
        response = self._responses.pop(0)
        if response.content:
            yield ChatDelta(content=response.content)
        yield ChatStreamEnd(response)

    async def aclose(self) -> None:
        """释放资源。"""
        return None


class HangingLLM:
    """complete 一直挂起的假客户端：用于测试等待 LLM 期间的中止。"""

    def __init__(self) -> None:
        self.model = "fake-model"
        self.calls = 0
        self.started = asyncio.Event()

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> ChatResponse:
        """挂起直到被取消。"""
        self.calls += 1
        self.started.set()
        await asyncio.Event().wait()
        return ChatResponse(content="unreachable")

    async def astream(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        """挂起直到被取消。"""
        self.calls += 1
        self.started.set()
        await asyncio.Event().wait()
        yield ChatStreamEnd(ChatResponse(content="unreachable"))

    async def aclose(self) -> None:
        """释放资源。"""
        return None


class HangingHandler:
    """调用就挂起并记录启动信号的处理器。"""

    def __init__(self) -> None:
        self.calls = 0
        self.started = asyncio.Event()

    async def __call__(
        self,
        params: Mapping[str, Any],
        context: ExecutionContext,
    ) -> Mapping[str, Any]:
        self.calls += 1
        self.started.set()
        await asyncio.Event().wait()
        return {"ok": True}


class AbortableHandler:
    """前两次调用挂起等待外部中止，第三次正常返回。"""

    def __init__(self) -> None:
        self.calls = 0
        self.started = asyncio.Event()

    async def __call__(
        self,
        params: Mapping[str, Any],
        context: ExecutionContext,
    ) -> Mapping[str, Any]:
        self.calls += 1
        if self.calls <= 2:
            self.started.set()
            await asyncio.Event().wait()
        return {"ok": True}


def _snapshot(
    handler: Any,
    *,
    name: str = "local_demo",
    effect: str = "read",
    risk: str = "low",
    permission: str = "demo:read",
) -> Any:
    """注册单个工具并返回快照。"""
    tool = ToolDefinition(
        name=name,
        version="1.0.0",
        description="测试工具",
        input_model=EmptyInput,
        output_model=McpToolOutput,
        handler=handler,
        policy=ToolPolicy(
            effect=effect,
            risk=risk,
            permission=permission,
            timeout_s=5.0,
        ),
        source="local",
    )
    registry = ToolRegistry()
    registry.register(tool)
    return registry.snapshot({tool.name: tool.version}, {tool.name: True})


def _runtime(snapshot: Any) -> ToolRuntime:
    """为快照里的工具装配运行时。"""
    return ToolRuntime(
        {name: True for name in snapshot.tools},
        healthy_dependencies=set(),
    )


def _context() -> ExecutionContext:
    return ExecutionContext(
        user_id="u-1",
        tenant_id="t-1",
        permissions=frozenset({"demo:read"}),
    )


def _tool_response(*calls: tuple[str, str, str]) -> ChatResponse:
    """构造一个带若干工具调用的响应。"""
    return ChatResponse(
        content=None,
        tool_calls=tuple(
            ToolCallRequest(id=call_id, name=name, arguments=arguments)
            for call_id, name, arguments in calls
        ),
    )


# ---------------------------------------------------------------- 用例


def test_abort_interrupts_tool_and_fills_aborted_receipts() -> None:
    """工具执行中中止：handler 被及时中断，未执行的调用补 ABORTED 回执。"""
    handler = HangingHandler()
    snapshot = _snapshot(handler)
    llm = FakeLLM(
        [
            _tool_response(
                ("c1", "local_demo", "{}"),
                ("c2", "local_demo", "{}"),
            ),
        ]
    )
    agent = AgentLoop(
        llm,
        snapshot,
        _runtime(snapshot),
        _context(),
        options=AgentLoopOptions(system_prompt=DEFAULT_SYSTEM_PROMPT),
    )

    async def scenario() -> RunOutcome:
        task = asyncio.ensure_future(agent.run("查一下"))
        await asyncio.wait_for(handler.started.wait(), timeout=1.0)
        assert agent.abort("ctrl+c") is True
        return await asyncio.wait_for(task, timeout=2.0)

    result = asyncio.run(scenario())

    assert result.status == "aborted"
    assert result.code == "ABORTED"
    assert result.abort_reason == "ctrl+c"
    assert result.text == ""
    assert handler.calls == 1
    assert len(llm.requests) == 1
    roles = [m.get("role") for m in agent.messages]
    assert roles == ["system", "user", "assistant", "tool", "tool"]
    receipts = [m for m in agent.messages if m.get("role") == "tool"]
    assert [r["tool_call_id"] for r in receipts] == ["c1", "c2"]
    for receipt in receipts:
        payload = json.loads(receipt["content"])
        # 功能点：回执是受控失败信封（error.code / error.retry_scope）
        assert payload["status"] == "error"
        assert payload["error"]["code"] == "ABORTED"
        assert payload["error"]["retry_scope"] == "never"


def test_next_turn_continues_after_abort_with_paired_history() -> None:
    """中止后下一轮可继续；历史中的 assistant tool_calls 与 tool 回执仍然成对。"""
    handler = HangingHandler()
    snapshot = _snapshot(handler)
    llm = FakeLLM(
        [
            _tool_response(("c1", "local_demo", "{}")),
            ChatResponse(content="第二轮答复"),
        ]
    )
    agent = AgentLoop(
        llm,
        snapshot,
        _runtime(snapshot),
        _context(),
        options=AgentLoopOptions(system_prompt=DEFAULT_SYSTEM_PROMPT),
    )

    async def scenario() -> RunOutcome:
        task = asyncio.ensure_future(agent.run("第一问"))
        await asyncio.wait_for(handler.started.wait(), timeout=1.0)
        agent.abort("ctrl+c")
        return await asyncio.wait_for(task, timeout=2.0)

    first = asyncio.run(scenario())
    second = asyncio.run(agent.run("第二问"))

    assert first.status == "aborted"
    assert first.code == "ABORTED"
    assert second.status == "completed"
    assert second.code == "NATURAL_STOP"
    assert second.text == "第二轮答复"
    second_request = llm.requests[1]["messages"]
    roles = [m.get("role") for m in second_request]
    assert roles == ["system", "user", "assistant", "tool", "user"]
    assert second_request[-1] == {"role": "user", "content": "第二问"}


def test_aborted_result_does_not_consume_retry_budget() -> None:
    """ABORTED 不计入同参重调预算：连续中止后再次同参调用仍会真正执行。"""
    handler = AbortableHandler()
    snapshot = _snapshot(handler)
    llm = FakeLLM(
        [
            _tool_response(("c1", "local_demo", "{}")),
            _tool_response(("c2", "local_demo", "{}")),
            _tool_response(("c3", "local_demo", "{}")),
            ChatResponse(content="第三次执行成功"),
        ]
    )
    agent = AgentLoop(
        llm,
        snapshot,
        _runtime(snapshot),
        _context(),
        options=AgentLoopOptions(
            system_prompt=DEFAULT_SYSTEM_PROMPT,
            call_retry_budget=1,
        ),
    )

    async def scenario() -> RunOutcome:
        for prompt in ("第一问", "第二问"):
            handler.started.clear()
            task = asyncio.ensure_future(agent.run(prompt))
            await asyncio.wait_for(handler.started.wait(), timeout=1.0)
            assert agent.abort("test") is True
            result = await asyncio.wait_for(task, timeout=2.0)
            assert result.status == "aborted"
            assert result.code == "ABORTED"
            assert result.abort_reason == "test"
        return await agent.run("第三问")

    final = asyncio.run(scenario())

    assert final.status == "completed"
    assert final.code == "NATURAL_STOP"
    assert final.text == "第三次执行成功"
    assert handler.calls == 3
    receipts = [
        m
        for request in llm.requests
        for m in request["messages"]
        if m.get("role") == "tool" and m.get("tool_call_id") == "c3"
    ]
    payload = json.loads(receipts[0]["content"])
    # 功能点：成功回执是受控信封，业务负载原样在 data 中
    assert payload["status"] == "ok"
    assert payload["data"] == {"ok": True, "data": None}


def test_abort_while_waiting_llm_rolls_back_user_message() -> None:
    """等待 LLM 响应期间中止：本轮 user 消息是孤儿，需撤掉。"""
    llm = HangingLLM()
    snapshot = _snapshot(HangingHandler())
    agent = AgentLoop(
        llm,
        snapshot,
        _runtime(snapshot),
        _context(),
        options=AgentLoopOptions(system_prompt=DEFAULT_SYSTEM_PROMPT),
    )

    async def scenario() -> RunOutcome:
        task = asyncio.ensure_future(agent.run("你好"))
        await asyncio.wait_for(llm.started.wait(), timeout=1.0)
        assert agent.abort("ui") is True
        return await asyncio.wait_for(task, timeout=2.0)

    result = asyncio.run(scenario())

    assert result.status == "aborted"
    assert result.code == "ABORTED"
    assert result.abort_reason == "ui"
    assert result.text == ""
    assert llm.calls == 1
    assert [m.get("role") for m in agent.messages] == ["system"]


def test_aborted_llm_response_with_partial_keeps_assistant_message() -> None:
    """LLM 响应自带 stop_reason="aborted" 且带部分文本：保留为 assistant 消息。"""
    llm = FakeLLM([ChatResponse(content="说到一半", stop_reason="aborted")])
    snapshot = _snapshot(HangingHandler())
    agent = AgentLoop(
        llm,
        snapshot,
        _runtime(snapshot),
        _context(),
        options=AgentLoopOptions(system_prompt=DEFAULT_SYSTEM_PROMPT),
    )

    result = asyncio.run(agent.run("你好"))

    assert result.status == "aborted"
    assert result.code == "ABORTED"
    assert result.text == "说到一半"
    assert [m.get("role") for m in agent.messages] == [
        "system",
        "user",
        "assistant",
    ]
    assert agent.messages[-1]["content"] == "说到一半"


def test_abort_from_approver_skips_handler() -> None:
    """审批回调里触发中止：handler 不执行，本轮照样以 stop_reason="aborted" 结束。"""
    handler = HangingHandler()
    snapshot = _snapshot(
        handler,
        name="local_dangerous",
        effect="read",
        risk="high",
        permission="demo:read",
    )
    llm = FakeLLM([_tool_response(("c-approve", "local_dangerous", "{}"))])
    holder: dict[str, AgentLoop] = {}

    def approver(call: Any, tool: ToolDefinition) -> bool:
        assert holder["agent"].abort("ui") is True
        return True

    agent = AgentLoop(
        llm,
        snapshot,
        _runtime(snapshot),
        _context(),
        options=AgentLoopOptions(
            system_prompt=DEFAULT_SYSTEM_PROMPT,
            approver=approver,
        ),
    )
    holder["agent"] = agent

    result = asyncio.run(agent.run("执行高风险操作"))

    assert result.status == "aborted"
    assert result.code == "ABORTED"
    assert result.abort_reason == "ui"
    assert handler.calls == 0
    roles = [m.get("role") for m in agent.messages]
    assert roles == ["system", "user", "assistant", "tool"]
    payload = json.loads(agent.messages[-1]["content"])
    assert payload["status"] == "error"
    assert payload["error"]["code"] == "ABORTED"


def test_abort_is_thread_safe_and_idle_returns_false() -> None:
    """跨线程调用 abort() 也能中止当前轮次；空闲时返回 False。"""
    handler = HangingHandler()
    snapshot = _snapshot(handler)
    llm = FakeLLM([_tool_response(("c1", "local_demo", "{}"))])
    agent = AgentLoop(
        llm,
        snapshot,
        _runtime(snapshot),
        _context(),
        options=AgentLoopOptions(system_prompt=DEFAULT_SYSTEM_PROMPT),
    )

    assert agent.abort("ui") is False

    async def scenario() -> RunOutcome:
        task = asyncio.ensure_future(agent.run("查"))
        await asyncio.wait_for(handler.started.wait(), timeout=1.0)
        accepted = await asyncio.to_thread(agent.abort, "button")
        assert accepted is True
        return await asyncio.wait_for(task, timeout=2.0)

    result = asyncio.run(scenario())

    assert result.status == "aborted"
    assert result.code == "ABORTED"
    assert result.abort_reason == "button"
    assert agent.abort("ui") is False
    assert handler.calls == 1
