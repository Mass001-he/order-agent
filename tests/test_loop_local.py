"""AgentLoop 接本地工具的测试（mock LLM，不联网）。"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any

import pytest

from order_agent.agent.loop import (
    BASE_SYSTEM_PROMPT,
    SCENARIO_HINT,
    AgentLoop,
)
from order_agent.agent.provider_adapter import (
    parse_tool_calls,
    to_provider_tool_message,
)
from order_agent.runtime.contracts import (
    EmptyInput,
    ExecutionContext,
    ToolResultMessage,
    UserLocationOutput,
)
from order_agent.runtime.executor import ToolRuntime
from order_agent.runtime.policy import ToolPolicy
from order_agent.runtime.registry import ToolDefinition, ToolRegistry
from order_agent.tools.local import build_local_tools, get_user_location


# ---------------------------------------------------------------- 假 LLM


@dataclass
class FakeFunction:
    name: str
    arguments: str


@dataclass
class FakeToolCall:
    id: str
    function: FakeFunction


@dataclass
class FakeMessage:
    content: str | None = None
    tool_calls: list[FakeToolCall] = field(default_factory=list)

    def model_dump(self, exclude_none: bool = False) -> dict[str, Any]:
        data: dict[str, Any] = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            data["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in self.tool_calls
            ]
        return data


@dataclass
class FakeChoice:
    message: FakeMessage


@dataclass
class FakeResponse:
    choices: list[FakeChoice]


class FakeCompletions:
    """记录请求参数的假 completions。"""

    def __init__(self, responses: list[FakeResponse]) -> None:
        self._responses = list(responses)
        self.requests: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> FakeResponse:
        self.requests.append(kwargs)
        return self._responses.pop(0)


class FakeChat:
    def __init__(self, responses: list[FakeResponse]) -> None:
        self.completions = FakeCompletions(responses)


class FakeLLM:
    """鸭子类型的 OpenAI 兼容异步客户端。"""

    def __init__(self, responses: list[FakeResponse], model: str = "fake-model") -> None:
        self.chat = FakeChat(responses)
        self.model = model

    @property
    def requests(self) -> list[dict[str, Any]]:
        return self.chat.completions.requests


def _text_response(text: str) -> FakeResponse:
    return FakeResponse(choices=[FakeChoice(message=FakeMessage(content=text))])


def _tool_response(
    call_id: str,
    name: str,
    arguments: str,
) -> FakeResponse:
    return FakeResponse(
        choices=[
            FakeChoice(
                message=FakeMessage(
                    content=None,
                    tool_calls=[
                        FakeToolCall(
                            id=call_id,
                            function=FakeFunction(name=name, arguments=arguments),
                        )
                    ],
                )
            )
        ]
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


def _run(agent: AgentLoop, prompt: str) -> str:
    return asyncio.run(agent.run(prompt))


# ---------------------------------------------------------------- 用例


def test_run_returns_plain_text() -> None:
    """LLM 直接返回纯文本时，run() 原样返回该文本。"""
    llm = FakeLLM([_text_response("您好，想喝点什么？")])
    agent = AgentLoop(llm, _local_snapshot(), _local_runtime(), _context())

    answer = _run(agent, "你好")

    assert answer == "您好，想喝点什么？"
    assert len(llm.requests) == 1

    request = llm.requests[0]
    assert request["model"] == "fake-model"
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
    assert payload["city"] == "北京"
    assert payload["area"] == "朝阳门"

    # assistant 的 tool_calls 也要原样回传
    assistant = [m for m in second_messages if m.get("role") == "assistant"]
    assert assistant[0]["tool_calls"][0]["function"]["name"] == (
        "local_get_user_location"
    )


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
    assert json.loads(receipts[0]["content"]) == {
        "code": "INVALID_ARGUMENT",
        "message": "工具参数不是合法 JSON 对象",
    }


def test_parse_tool_calls_splits_valid_and_invalid() -> None:
    """同一批 tool_calls 里合法与非法参数被分开处理。"""
    message = FakeMessage(
        content=None,
        tool_calls=[
            FakeToolCall(id="c1", function=FakeFunction(name="a", arguments='{"x": 1}')),
            FakeToolCall(id="c2", function=FakeFunction(name="b", arguments="oops")),
            FakeToolCall(id="c3", function=FakeFunction(name="c", arguments="")),
        ],
    )

    calls, invalid = parse_tool_calls(message)

    assert [(c.id, c.name, c.arguments) for c in calls] == [
        ("c1", "a", {"x": 1}),
        ("c3", "c", {}),
    ]
    assert len(invalid) == 1
    assert invalid[0]["role"] == "tool"
    assert invalid[0]["tool_call_id"] == "c2"


def test_to_provider_tool_message() -> None:
    """工具结果转成 provider 的 tool 消息。"""
    result = ToolResultMessage(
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


def test_max_rounds_exceeded() -> None:
    """模型一直要调工具时，超过 max_rounds 抛 MAX_ROUNDS_EXCEEDED。"""
    responses = [
        _tool_response(f"call-{i}", "local_get_user_location", "{}")
        for i in range(3)
    ]
    llm = FakeLLM(responses)
    agent = AgentLoop(
        llm,
        _local_snapshot(),
        _local_runtime(),
        _context(),
        max_rounds=3,
    )

    with pytest.raises(RuntimeError, match="MAX_ROUNDS_EXCEEDED"):
        _run(agent, "一直调")


def test_agent_requires_model_name() -> None:
    """既没有显式 model、客户端也没有 model 属性时报错。"""
    llm = FakeLLM([_text_response("x")])
    llm.model = ""

    with pytest.raises(ValueError, match="模型名"):
        AgentLoop(llm, _local_snapshot(), _local_runtime(), _context())


def test_multi_turn_keeps_history() -> None:
    """第二轮的请求会带上第一轮的历史消息。"""
    llm = FakeLLM([_text_response("第一轮"), _text_response("第二轮")])
    agent = AgentLoop(llm, _local_snapshot(), _local_runtime(), _context())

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
    agent = AgentLoop(llm, _local_snapshot(), _local_runtime(), _context())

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
    assert payload["code"] == "APPROVAL_REQUIRED"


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
        approver=approver,
    )

    answer = _run(agent, "执行高风险操作")

    assert answer == "已完成。"
    assert approvals == [("call-hi", "local_dangerous")]
    tool_messages = [
        m for m in llm.requests[1]["messages"] if m.get("role") == "tool"
    ]
    payload = json.loads(tool_messages[0]["content"])
    assert payload["city"] == "北京"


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
        approver=lambda call, tool: False,
    )

    _run(agent, "执行高风险操作")

    tool_messages = [
        m for m in llm.requests[1]["messages"] if m.get("role") == "tool"
    ]
    payload = json.loads(tool_messages[0]["content"])
    assert payload["code"] == "APPROVAL_REQUIRED"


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
    assert payload["code"] == "APPROVAL_REQUIRED"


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
        confirmer=confirmer,
    )

    answer = _run(agent, "执行不可逆操作")

    assert answer == "已完成。"
    assert confirmations == [("call-c", "local_commit")]
    tool_messages = [
        m for m in llm.requests[1]["messages"] if m.get("role") == "tool"
    ]
    payload = json.loads(tool_messages[0]["content"])
    assert payload["city"] == "北京"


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
        confirmer=lambda call, tool: False,
    )

    _run(agent, "执行不可逆操作")

    tool_messages = [
        m for m in llm.requests[1]["messages"] if m.get("role") == "tool"
    ]
    payload = json.loads(tool_messages[0]["content"])
    assert payload["code"] == "APPROVAL_REQUIRED"