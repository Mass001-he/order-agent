"""AgentLoop 接本地工具的测试（mock LLM，不联网）。"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict

from order_agent.agent import (
    DEFAULT_SYSTEM_PROMPT,
    AgentHooks,
    AgentLoop,
    AgentLoopOptions,
    LoopGuard,
    MaxRoundsGuard,
)
from order_agent.agent.prompts import BASE_SYSTEM_PROMPT, SCENARIO_HINT
from order_agent.agent.tool_call_adapter import (
    parse_tool_calls,
    to_provider_tool_message,
)
from order_agent.llm.contracts import (
    ChatDelta,
    ChatResponse,
    ChatStreamEnd,
    Message,
    StreamEvent,
    TokenUsage,
    ToolCallRequest,
)
from order_agent.llm.errors import LLMError
from order_agent.llm.quota import LLMQuota
from order_agent.runtime.contracts import (
    EmptyInput,
    ExecutionContext,
    ToolBusinessError,
    UserLocationOutput,
)
from order_agent.runtime.executor import ToolRuntime
from order_agent.runtime.policy import ToolPolicy
from order_agent.runtime.registry import ToolDefinition, ToolRegistry
from order_agent.runtime.results import ControlledToolResult
from order_agent.tools.local import build_local_tools, get_user_location


# ---------------------------------------------------------------- 假 LLM


class FakeLLM:
    """实现 LLMProvider 协议的假客户端。"""

    def __init__(
        self,
        responses: list[ChatResponse | Exception],
        model: str = "fake-model",
    ) -> None:
        self._responses = list(responses)
        self.model = model
        self.requests: list[dict[str, Any]] = []

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> ChatResponse:
        """按预设顺序返回响应；预设里放异常则抛出。"""
        self.requests.append(
            {
                "messages": list(messages),
                "tools": tools,
                "tool_choice": tool_choice,
            }
        )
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
        self.requests.append(
            {
                "messages": list(messages),
                "tools": tools,
                "tool_choice": tool_choice,
            }
        )
        result = self._responses.pop(0)
        if isinstance(result, Exception):
            raise result
        if result.content:
            yield ChatDelta(content=result.content)
        yield ChatStreamEnd(result)

    async def aclose(self) -> None:
        """释放资源。"""
        return None


class LooseArgs(BaseModel):
    """接受任意参数的工具入参模型（用于验证参数参与指纹计算）。"""

    model_config = ConfigDict(extra="allow")


class FailingHandler:
    """永远失败的处理器。"""

    def __init__(self) -> None:
        self.calls = 0

    async def __call__(
        self,
        params: Mapping[str, Any],
        context: ExecutionContext,
    ) -> Mapping[str, Any]:
        """记录调用次数后抛出业务错误。"""
        self.calls += 1
        raise ToolBusinessError("TOOL_FAILED", "工具挂了", retry_scope="never")


def _text_response(text: str) -> ChatResponse:
    """构造一个纯文本回复。"""
    return ChatResponse(content=text)


def _tool_response(
    call_id: str,
    name: str,
    arguments: str,
) -> ChatResponse:
    """构造一个带工具调用的回复。"""
    return ChatResponse(
        content=None,
        tool_calls=(ToolCallRequest(id=call_id, name=name, arguments=arguments),),
    )


# ------------------------------------------------------------ 装配辅助


def _local_runtime() -> ToolRuntime:
    """装配只挂本地工具的运行时。"""
    tools = build_local_tools()
    registry = ToolRegistry()
    for tool in tools:
        registry.register(tool)
    enabled = {tool.name: True for tool in tools}
    return ToolRuntime(enabled, healthy_dependencies={"local-profile-store"})


def _local_snapshot():
    tools = build_local_tools()
    registry = ToolRegistry()
    for tool in tools:
        registry.register(tool)
    routes = {tool.name: tool.version for tool in tools}
    return registry.snapshot(routes, {name: True for name in routes})


def _context() -> ExecutionContext:
    return ExecutionContext(
        user_id="cust-1001",
        tenant_id="demo-tenant",
        permissions=frozenset({"profile:read"}),
    )


def _high_risk_snapshot():
    """构造一个只挂高风险工具的快照。"""
    registry = ToolRegistry()
    tool = ToolDefinition(
        name="local_dangerous",
        version="1.0.0",
        description="高风险操作",
        input_model=EmptyInput,
        output_model=UserLocationOutput,
        handler=get_user_location,
        policy=ToolPolicy(
            effect="read",
            risk="high",
            permission="profile:read",
            timeout_s=1.0,
            dependencies=("local-profile-store",),
        ),
        source="local",
    )
    registry.register(tool)
    routes = {tool.name: tool.version}
    return registry.snapshot(routes, {tool.name: True})


def _irreversible_snapshot():
    """构造一个只挂不可逆工具的快照。"""
    registry = ToolRegistry()
    tool = ToolDefinition(
        name="local_commit",
        version="1.0.0",
        description="不可逆操作",
        input_model=EmptyInput,
        output_model=UserLocationOutput,
        handler=get_user_location,
        policy=ToolPolicy(
            effect="commit",
            risk="high",
            permission="profile:read",
            timeout_s=1.0,
            dependencies=("local-profile-store",),
        ),
        source="local",
    )
    registry.register(tool)
    routes = {tool.name: tool.version}
    return registry.snapshot(routes, {tool.name: True})


def _failing_snapshot(handler: FailingHandler):
    """构造一个只挂失败工具的快照。"""
    registry = ToolRegistry()
    tool = ToolDefinition(
        name="local_broken",
        version="1.0.0",
        description="总是失败的工具",
        input_model=LooseArgs,
        output_model=UserLocationOutput,
        handler=handler,
        policy=ToolPolicy(
            effect="read",
            risk="low",
            permission="profile:read",
            timeout_s=1.0,
        ),
        source="local",
    )
    registry.register(tool)
    routes = {tool.name: tool.version}
    return registry.snapshot(routes, {tool.name: True})


def _run(agent: AgentLoop, prompt: str) -> str:
    """运行一轮并取回复文本。"""
    return asyncio.run(agent.run(prompt)).text


# ---------------------------------------------------------------- 用例


def test_run_returns_plain_text() -> None:
    """LLM 直接返回纯文本时，run() 原样返回该文本。"""
    llm = FakeLLM([_text_response("您好，想喝点什么？")])
    # 内核不内置 system prompt：断言 system 消息的用例需显式传入
    agent = AgentLoop(
        llm,
        _local_snapshot(),
        _local_runtime(),
        _context(),
        options=AgentLoopOptions(system_prompt=DEFAULT_SYSTEM_PROMPT),
    )

    answer = _run(agent, "你好")

    assert answer == "您好，想喝点什么？"
    assert len(llm.requests) == 1

    request = llm.requests[0]
    assert llm.model == "fake-model"
    assert request["tool_choice"] == "auto"
    assert request["tools"][0]["function"]["name"] == "local_get_user_location"
    assert request["messages"][0]["role"] == "system"
    assert request["messages"][0]["content"] == BASE_SYSTEM_PROMPT + "\n" + SCENARIO_HINT
    assert request["messages"][1] == {"role": "user", "content": "你好"}


def test_tool_call_is_executed_and_fed_back() -> None:
    """LLM 发出 tool_call 时会执行工具，第二轮收到 role=tool 消息。"""
    llm = FakeLLM(
        [
            _tool_response("call-1", "local_get_user_location", "{}"),
            _text_response("您在朝阳门，推荐生椰拿铁大杯。"),
        ]
    )
    agent = AgentLoop(llm, _local_snapshot(), _local_runtime(), _context())

    answer = _run(agent, "我在哪？")

    assert answer == "您在朝阳门，推荐生椰拿铁大杯。"
    assert len(llm.requests) == 2

    second_messages = llm.requests[1]["messages"]
    tool_messages = [m for m in second_messages if m.get("role") == "tool"]
    assert len(tool_messages) == 1
    assert tool_messages[0]["tool_call_id"] == "call-1"

    payload = json.loads(tool_messages[0]["content"])
    # 功能点：模型 Context 里只出现受控信封（status/data/meta）
    assert payload["status"] == "ok"
    assert payload["data"]["city"] == "北京"
    assert payload["data"]["area"] == "朝阳门"

    # assistant 的 tool_calls 也要原样回传
    assistant = [m for m in second_messages if m.get("role") == "assistant"]
    assert assistant[0]["tool_calls"][0]["function"]["name"] == (
        "local_get_user_location"
    )
    assert assistant[0]["tool_calls"][0]["id"] == "call-1"


def test_invalid_arguments_get_receipt_instead_of_raising() -> None:
    """LLM 返回非法 JSON 参数时补一条回执，不抛异常。"""
    llm = FakeLLM(
        [
            _tool_response("call-2", "local_get_user_location", "not-json"),
            _text_response("参数有问题，我换个说法再问一次。"),
        ]
    )
    agent = AgentLoop(llm, _local_snapshot(), _local_runtime(), _context())

    answer = _run(agent, "查一下")

    assert answer == "参数有问题，我换个说法再问一次。"

    second_messages = llm.requests[1]["messages"]
    receipts = [m for m in second_messages if m.get("role") == "tool"]
    assert len(receipts) == 1
    assert receipts[0]["tool_call_id"] == "call-2"
    payload = json.loads(receipts[0]["content"])
    assert payload["status"] == "error"
    assert payload["error"] == {
        "code": "INVALID_ARGUMENT",
        "message": "工具参数不是合法 JSON 对象",
        "retry_scope": "new_args",
    }


def test_parse_tool_calls_splits_valid_and_invalid() -> None:
    """同一批 tool_calls 里合法与非法参数被分开处理。"""
    tool_calls = [
        ToolCallRequest(id="c1", name="a", arguments='{"x": 1}'),
        ToolCallRequest(id="c2", name="b", arguments="oops"),
        ToolCallRequest(id="c3", name="c", arguments=""),
    ]

    calls, invalid = parse_tool_calls(tool_calls)

    assert [(c.id, c.name, c.arguments) for c in calls] == [
        ("c1", "a", {"x": 1}),
        ("c3", "c", {}),
    ]
    assert len(invalid) == 1
    # 功能点：参数非法回执为 RawToolResult（后续再经 ResultGovernor 治理）
    assert invalid[0].tool_call_id == "c2"
    assert invalid[0].is_error is True
    assert invalid[0].error is not None
    assert invalid[0].error.code == "INVALID_ARGUMENT"


def test_to_provider_tool_message() -> None:
    """工具结果转成 provider 的 tool 消息。"""
    result = ControlledToolResult(
        tool_call_id="call-1",
        tool_name="local_get_user_location",
        content='{"city": "北京"}',
        is_error=False,
    )

    assert to_provider_tool_message(result) == {
        "role": "tool",
        "tool_call_id": "call-1",
        "content": '{"city": "北京"}',
    }


def test_max_rounds_reports_max_turns_exceeded() -> None:
    """模型一直要调工具时，LoopGuard 的轮次护栏在最后一轮叫停（stopped / MAX_TURNS_EXCEEDED）。"""
    responses = [
        _tool_response(f"call-{i}", "local_get_user_location", "{}")
        for i in range(3)
    ]
    llm = FakeLLM(responses)
    # 轮次上限从 loop 内核上移到护栏层：组装 LoopGuard 并通过钩子注入
    guard = LoopGuard([MaxRoundsGuard(3)])
    agent = AgentLoop(
        llm,
        _local_snapshot(),
        _local_runtime(),
        _context(),
        options=AgentLoopOptions(
            hooks=AgentHooks(finish_turn=guard.after_turn, finalize=guard.finalize),
        ),
    )

    result = asyncio.run(agent.run("一直调"))

    assert result.status == "stopped"
    assert result.code == "MAX_TURNS_EXCEEDED"
    assert result.completed is False
    assert result.artifact is None
    assert result.text == ""
    assert result.message == "任务未完成，已达到 3 轮上限"


def test_agent_requires_model_name() -> None:
    """既没有显式 model、客户端也没有 model 属性时报错。"""
    llm = FakeLLM([_text_response("x")])
    llm.model = ""

    with pytest.raises(ValueError, match="模型名"):
        AgentLoop(llm, _local_snapshot(), _local_runtime(), _context())


def test_multi_turn_keeps_history() -> None:
    """第二轮的请求会带上第一轮的历史消息。"""
    llm = FakeLLM([_text_response("第一轮"), _text_response("第二轮")])
    agent = AgentLoop(
        llm,
        _local_snapshot(),
        _local_runtime(),
        _context(),
        options=AgentLoopOptions(system_prompt=DEFAULT_SYSTEM_PROMPT),
    )

    _run(agent, "第一问")
    _run(agent, "第二问")

    second_messages = llm.requests[1]["messages"]
    assert [m.get("role") for m in second_messages] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert second_messages[2]["content"] == "第一轮"
    assert second_messages[3]["content"] == "第二问"


def test_reset_clears_history() -> None:
    """reset() 之后重新从 system 消息开始。"""
    llm = FakeLLM([_text_response("第一轮"), _text_response("第二轮")])
    agent = AgentLoop(
        llm,
        _local_snapshot(),
        _local_runtime(),
        _context(),
        options=AgentLoopOptions(system_prompt=DEFAULT_SYSTEM_PROMPT),
    )

    _run(agent, "第一问")
    agent.reset()
    _run(agent, "第二问")

    second_messages = llm.requests[1]["messages"]
    assert [m.get("role") for m in second_messages] == ["system", "user"]


def test_high_risk_tool_is_denied_without_approver() -> None:
    """高风险工具没有批准器时不执行，只回一条 APPROVAL_REQUIRED。"""
    llm = FakeLLM(
        [
            _tool_response("call-hi", "local_dangerous", "{}"),
            _text_response("好的，已取消。"),
        ]
    )
    agent = AgentLoop(
        llm,
        _high_risk_snapshot(),
        _local_runtime(),
        _context(),
    )

    answer = _run(agent, "执行高风险操作")

    assert answer == "好的，已取消。"
    tool_messages = [
        m for m in llm.requests[1]["messages"] if m.get("role") == "tool"
    ]
    assert len(tool_messages) == 1
    payload = json.loads(tool_messages[0]["content"])
    assert payload["status"] == "error"
    assert payload["error"]["code"] == "APPROVAL_REQUIRED"


def test_high_risk_tool_executes_after_approval() -> None:
    """批准之后高风险工具才会真正执行。"""
    llm = FakeLLM(
        [
            _tool_response("call-hi", "local_dangerous", "{}"),
            _text_response("已完成。"),
        ]
    )
    approvals: list[tuple[str, str]] = []

    def approver(call: Any, tool: ToolDefinition) -> bool:
        approvals.append((call.id, tool.name))
        return True

    agent = AgentLoop(
        llm,
        _high_risk_snapshot(),
        _local_runtime(),
        _context(),
        options=AgentLoopOptions(approver=approver),
    )

    answer = _run(agent, "执行高风险操作")

    assert answer == "已完成。"
    assert approvals == [("call-hi", "local_dangerous")]
    tool_messages = [
        m for m in llm.requests[1]["messages"] if m.get("role") == "tool"
    ]
    payload = json.loads(tool_messages[0]["content"])
    assert payload["status"] == "ok"
    assert payload["data"]["city"] == "北京"


def test_high_risk_tool_denied_when_approver_refuses() -> None:
    """批准器拒绝时同样不执行。"""
    llm = FakeLLM(
        [
            _tool_response("call-hi", "local_dangerous", "{}"),
            _text_response("已取消。"),
        ]
    )
    agent = AgentLoop(
        llm,
        _high_risk_snapshot(),
        _local_runtime(),
        _context(),
        options=AgentLoopOptions(approver=lambda call, tool: False),
    )

    _run(agent, "执行高风险操作")

    tool_messages = [
        m for m in llm.requests[1]["messages"] if m.get("role") == "tool"
    ]
    payload = json.loads(tool_messages[0]["content"])
    assert payload["status"] == "error"
    assert payload["error"]["code"] == "APPROVAL_REQUIRED"


def test_irreversible_tool_is_denied_without_confirmer() -> None:
    """不可逆工具没有放行方时不执行，只回一条拒绝结果。"""
    llm = FakeLLM(
        [
            _tool_response("call-c", "local_commit", "{}"),
            _text_response("好的，已取消。"),
        ]
    )
    agent = AgentLoop(
        llm,
        _irreversible_snapshot(),
        _local_runtime(),
        _context(),
    )

    answer = _run(agent, "执行不可逆操作")

    assert answer == "好的，已取消。"
    tool_messages = [
        m for m in llm.requests[1]["messages"] if m.get("role") == "tool"
    ]
    payload = json.loads(tool_messages[0]["content"])
    assert payload["status"] == "error"
    assert payload["error"]["code"] == "APPROVAL_REQUIRED"


def test_irreversible_tool_executes_after_confirmation() -> None:
    """确认之后不可逆工具才会真正执行。"""
    llm = FakeLLM(
        [
            _tool_response("call-c", "local_commit", "{}"),
            _text_response("已完成。"),
        ]
    )
    confirmations: list[tuple[str, str]] = []

    def confirmer(call: Any, tool: ToolDefinition) -> bool:
        confirmations.append((call.id, tool.name))
        return True

    agent = AgentLoop(
        llm,
        _irreversible_snapshot(),
        _local_runtime(),
        _context(),
        options=AgentLoopOptions(confirmer=confirmer),
    )

    answer = _run(agent, "执行不可逆操作")

    assert answer == "已完成。"
    assert confirmations == [("call-c", "local_commit")]
    tool_messages = [
        m for m in llm.requests[1]["messages"] if m.get("role") == "tool"
    ]
    payload = json.loads(tool_messages[0]["content"])
    assert payload["status"] == "ok"
    assert payload["data"]["city"] == "北京"


def test_irreversible_tool_denied_when_confirmer_refuses() -> None:
    """确认器拒绝时同样不执行。"""
    llm = FakeLLM(
        [
            _tool_response("call-c", "local_commit", "{}"),
            _text_response("已取消。"),
        ]
    )
    agent = AgentLoop(
        llm,
        _irreversible_snapshot(),
        _local_runtime(),
        _context(),
        options=AgentLoopOptions(confirmer=lambda call, tool: False),
    )

    _run(agent, "执行不可逆操作")

    tool_messages = [
        m for m in llm.requests[1]["messages"] if m.get("role") == "tool"
    ]
    payload = json.loads(tool_messages[0]["content"])
    assert payload["status"] == "error"
    assert payload["error"]["code"] == "APPROVAL_REQUIRED"


# ------------------------------------------------------- LLM 失败回滚孤儿消息


def test_llm_failure_rolls_back_the_user_message() -> None:
    """LLM 调用失败时撤掉本轮 user 消息，不留孤儿。"""
    llm = FakeLLM([LLMError("连接被拒绝")])
    agent = AgentLoop(
        llm,
        _local_snapshot(),
        _local_runtime(),
        _context(),
        options=AgentLoopOptions(system_prompt=DEFAULT_SYSTEM_PROMPT),
    )

    with pytest.raises(LLMError):
        _run(agent, "你好")

    assert [m.get("role") for m in agent.messages] == ["system"]


def test_next_turn_does_not_carry_the_orphan_message() -> None:
    """失败的那一轮不留残影，下一轮只带自己的问题。"""
    llm = FakeLLM(
        [
            LLMError("连接被拒绝"),
            _text_response("第二个问题已回答"),
        ]
    )
    agent = AgentLoop(
        llm,
        _local_snapshot(),
        _local_runtime(),
        _context(),
        options=AgentLoopOptions(system_prompt=DEFAULT_SYSTEM_PROMPT),
    )

    with pytest.raises(LLMError):
        _run(agent, "第一个问题")
    answer = _run(agent, "第二个问题")

    assert answer == "第二个问题已回答"
    second_messages = llm.requests[1]["messages"]
    assert [m.get("role") for m in second_messages] == ["system", "user"]
    assert second_messages[1]["content"] == "第二个问题"


# ------------------------------------------------------------ 同参重调预算


def test_same_call_retry_budget_is_capped() -> None:
    """同一 (工具, 参数) 反复失败时，预算用尽后不再执行。"""
    handler = FailingHandler()
    llm = FakeLLM(
        [
            _tool_response("c1", "local_broken", "{}"),
            _tool_response("c2", "local_broken", "{}"),
            _tool_response("c3", "local_broken", "{}"),
            _text_response("我换个说法。"),
        ]
    )
    agent = AgentLoop(
        llm,
        _failing_snapshot(handler),
        _local_runtime(),
        _context(),
        options=AgentLoopOptions(call_retry_budget=2),
    )

    answer = _run(agent, "一直调")

    assert answer == "我换个说法。"
    # 只真正执行了两次，第三次被预算拦住
    assert handler.calls == 2

    receipts = [
        m
        for request in llm.requests
        for m in request["messages"]
        if m.get("role") == "tool" and m.get("tool_call_id") == "c3"
    ]
    payload = json.loads(receipts[0]["content"])
    assert payload["status"] == "error"
    assert payload["error"]["code"] == "RETRY_BUDGET_EXCEEDED"


def test_different_arguments_get_a_separate_budget() -> None:
    """换了参数就是另一次调用，预算各自算。"""
    handler = FailingHandler()
    llm = FakeLLM(
        [
            _tool_response("c1", "local_broken", '{"x": 1}'),
            _tool_response("c2", "local_broken", '{"x": 2}'),
            _text_response("都失败了。"),
        ]
    )
    agent = AgentLoop(
        llm,
        _failing_snapshot(handler),
        _local_runtime(),
        _context(),
        options=AgentLoopOptions(call_retry_budget=1),
    )

    _run(agent, "试两个参数")

    assert handler.calls == 2


def test_reset_clears_the_fingerprint_budget() -> None:
    """reset() 后指纹账清空，同样的调用可以重新执行。"""
    handler = FailingHandler()
    llm = FakeLLM(
        [
            _tool_response("c1", "local_broken", "{}"),
            _tool_response("c2", "local_broken", "{}"),
            _tool_response("c3", "local_broken", "{}"),
            _text_response("我换个说法。"),
            _tool_response("c4", "local_broken", "{}"),
            _text_response("又试了一次。"),
        ]
    )
    agent = AgentLoop(
        llm,
        _failing_snapshot(handler),
        _local_runtime(),
        _context(),
        options=AgentLoopOptions(call_retry_budget=2),
    )

    _run(agent, "一直调")
    assert handler.calls == 2

    agent.reset()

    _run(agent, "再来一次")
    # reset 后预算重新开始算
    assert handler.calls == 3


def test_reset_clears_the_quota_ledger() -> None:
    """reset() 同时清空配额账本。"""
    quota = LLMQuota()
    quota.take_retry()
    llm = FakeLLM([_text_response("x")])
    agent = AgentLoop(
        llm,
        _local_snapshot(),
        _local_runtime(),
        _context(),
        options=AgentLoopOptions(quota=quota),
    )

    agent.reset()

    assert quota.retries_used == 0
    assert quota.session_tokens == 0


def test_run_opens_a_new_turn_budget() -> None:
    """每次 run() 开启新的轮次账，会话账保留。"""
    quota = LLMQuota()
    quota.charge(TokenUsage(prompt_tokens=100, completion_tokens=0, total_tokens=100))
    llm = FakeLLM([_text_response("x")])
    agent = AgentLoop(
        llm,
        _local_snapshot(),
        _local_runtime(),
        _context(),
        options=AgentLoopOptions(quota=quota),
    )

    _run(agent, "你好")

    assert quota.turn_tokens == 0
    assert quota.session_tokens == 100