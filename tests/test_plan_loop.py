"""AgentLoop 计划钩子测试：进度卡注入（不污染历史）、异常降级、finish_task 计划闸门。"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any

from order_agent.agent import (
    AgentHooks,
    AgentLoop,
    AgentLoopOptions,
    append_system_context,
)
from order_agent.llm.contracts import (
    ChatDelta,
    ChatResponse,
    ChatStreamEnd,
    Message,
    StreamEvent,
    ToolCallRequest,
)
from order_agent.planning import (
    PLAN_CONTEXT_HEADER,
    InMemoryPlanStore,
    StepSpec,
    make_plan_context_transform,
)
from order_agent.toolchain import ToolchainOptions, build_toolchain

BASE_PROMPT = "你是测试助手"


class FakeLLM:
    """实现 LLMProvider 协议的假客户端（记录每次请求的 messages）。"""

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
        """按预设顺序返回响应，并记录请求参数。"""
        self.requests.append(
            {"messages": list(messages), "tools": tools, "tool_choice": tool_choice}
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
        """按预设顺序以流式事件返回响应，并记录请求参数。"""
        self.requests.append(
            {"messages": list(messages), "tools": tools, "tool_choice": tool_choice}
        )
        response = self._responses.pop(0)
        if response.content:
            yield ChatDelta(content=response.content)
        yield ChatStreamEnd(response)

    async def aclose(self) -> None:
        """释放资源（空操作）。"""
        return None


def _text_response(text: str) -> ChatResponse:
    """构造纯文本回复。"""
    return ChatResponse(content=text)


def _tool_response(call_id: str, name: str, arguments: str) -> ChatResponse:
    """构造带单个工具调用的回复。"""
    return ChatResponse(
        content=None,
        tool_calls=(ToolCallRequest(id=call_id, name=name, arguments=arguments),),
    )


# ---------------------------------------------------------------- 进度卡拼接


def test_append_system_context_appends_card_to_system_message() -> None:
    """有 system 消息时把进度卡拼到第一条 system 末尾，且不修改原消息列表。"""
    messages: list[Message] = [
        {"role": "system", "content": BASE_PROMPT},
        {"role": "user", "content": "你好"},
    ]
    injected = append_system_context(messages, "计划卡内容", header=PLAN_CONTEXT_HEADER)

    assert injected[0]["content"] == BASE_PROMPT + PLAN_CONTEXT_HEADER + "计划卡内容"
    assert injected[1] == {"role": "user", "content": "你好"}
    # 原列表与原消息对象都未被污染
    assert messages[0]["content"] == BASE_PROMPT
    assert len(messages) == 2


def test_append_system_context_inserts_system_when_absent() -> None:
    """历史里没有 system 消息时，在最前面插入一条 system 承载进度卡。"""
    messages: list[Message] = [{"role": "user", "content": "你好"}]
    injected = append_system_context(messages, "计划卡内容", header=PLAN_CONTEXT_HEADER)

    assert injected[0] == {"role": "system", "content": "计划卡内容"}
    assert injected[1] == {"role": "user", "content": "你好"}
    assert len(messages) == 1


def test_append_system_context_noop_when_card_missing() -> None:
    """无进度卡（None / 空串）时原样返回新列表。"""
    messages: list[Message] = [{"role": "user", "content": "你好"}]

    for empty in (None, ""):
        result = append_system_context(messages, empty, header=PLAN_CONTEXT_HEADER)
        assert result == messages
        assert result is not messages


# ---------------------------------------------------------------- Loop 注入


def test_agent_loop_injects_plan_card_each_round_without_polluting_history() -> None:
    """AgentLoop 每轮调 context transform 拼进请求视图；对话历史不被写入进度卡。"""
    calls: list[int] = []

    def transform(messages: Sequence[Message], _round_ctx: Any) -> list[Message]:
        calls.append(1)
        return append_system_context(
            messages, f"计划卡#{len(calls)}", header=PLAN_CONTEXT_HEADER
        )

    store = InMemoryPlanStore()
    chain = build_toolchain(
        options=ToolchainOptions(
            include_local=True,
            include_mcp=False,
            plan_store=store,
            trace_id="trace-card",
        )
    )
    llm = FakeLLM(
        [
            _tool_response("call-1", "local_get_user_location", "{}"),
            _text_response("你在朝阳门"),
        ]
    )
    agent = AgentLoop(
        llm,
        chain.snapshot,
        chain.runtime,
        chain.context,
        options=AgentLoopOptions(
            system_prompt=BASE_PROMPT,
            hooks=AgentHooks(context_transforms=(transform,)),
        ),
    )

    outcome = asyncio.run(agent.run("我在哪"))
    assert outcome.text == "你在朝阳门"
    assert len(calls) == 2

    first_system = llm.requests[0]["messages"][0]
    second_system = llm.requests[1]["messages"][0]
    assert first_system["role"] == "system"
    assert (
        first_system["content"]
        == BASE_PROMPT + PLAN_CONTEXT_HEADER + "计划卡#1"
    )
    # 第二轮：进度卡刷新为 #2，历史里的 system 没有被重复追加
    assert second_system["content"] == BASE_PROMPT + PLAN_CONTEXT_HEADER + "计划卡#2"
    assert second_system["content"].count("计划卡") == 1
    assert BASE_PROMPT == llm.requests[1]["messages"][0]["content"].split(
        PLAN_CONTEXT_HEADER
    )[0]


def test_agent_loop_degrades_when_plan_context_transform_fails() -> None:
    """进度卡变换异常时降级为无进度卡，不影响本轮对话。"""

    def broken_transform(messages: Sequence[Message], _round_ctx: Any) -> list[Message]:
        raise RuntimeError("plan store down")

    store = InMemoryPlanStore()
    chain = build_toolchain(
        options=ToolchainOptions(
            include_local=True,
            include_mcp=False,
            plan_store=store,
            trace_id="trace-degrade",
        )
    )
    llm = FakeLLM([_text_response("正常回复")])
    agent = AgentLoop(
        llm,
        chain.snapshot,
        chain.runtime,
        chain.context,
        options=AgentLoopOptions(
            system_prompt=BASE_PROMPT,
            hooks=AgentHooks(context_transforms=(broken_transform,)),
        ),
    )

    outcome = asyncio.run(agent.run("你好"))
    assert outcome.text == "正常回复"
    assert llm.requests[0]["messages"][0]["content"] == BASE_PROMPT


# ---------------------------------------------------------------- 端到端闸门


def test_loop_finish_task_blocked_while_active_plan_exists() -> None:
    """活跃计划存在时：模型调 finish_task 被业务预检查拒绝，错误回执进入下轮上下文。"""
    store = InMemoryPlanStore()
    plan = store.create_plan(
        goal="完成点单",
        constraints=["只读"],
        steps=[
            StepSpec(id="s1", objective="查询门店", success_criteria=["拿到门店列表"])
        ],
        trace_id="trace-loop",
    )
    chain = build_toolchain(
        options=ToolchainOptions(
            include_local=True,
            include_mcp=False,
            plan_store=store,
            trace_id="trace-loop",
        )
    )
    llm = FakeLLM(
        [
            _tool_response("call-finish", "finish_task", '{"message": "完成了"}'),
            _text_response("收到，计划还没完成，继续推进。"),
        ]
    )
    agent = AgentLoop(
        llm,
        chain.snapshot,
        chain.runtime,
        chain.context,
        options=AgentLoopOptions(
            system_prompt=BASE_PROMPT,
            # 功能点（planning）：每轮进度卡经上下文变换钩子由活跃计划渲染
            hooks=AgentHooks(
                context_transforms=(
                    make_plan_context_transform(store, trace_id="trace-loop"),
                )
            ),
        ),
    )

    outcome = asyncio.run(agent.run("帮我点咖啡"))
    assert outcome.text == "收到，计划还没完成，继续推进。"
    assert len(llm.requests) == 2

    # 第一轮 system 前缀带进度卡（计划 id / 约束 / 可执行步骤）
    first_system = llm.requests[0]["messages"][0]["content"]
    assert BASE_PROMPT + PLAN_CONTEXT_HEADER in first_system
    assert plan.plan_id in first_system
    assert "约束：只读" in first_system
    assert "- s1：查询门店（验收：拿到门店列表）" in first_system

    # 第二轮：工具回执为受控错误信封，错误码 PLAN_NOT_COMPLETED
    tool_messages = [
        message
        for message in llm.requests[1]["messages"]
        if message.get("role") == "tool"
    ]
    assert len(tool_messages) == 1
    envelope = json.loads(tool_messages[0]["content"])
    assert envelope["status"] == "error"
    assert envelope["error"]["code"] == "PLAN_NOT_COMPLETED"
    assert plan.plan_id in envelope["error"]["message"]

    # 计划未被 finish_task 改动，仍然 active
    still = store.get_plan(plan.plan_id)
    assert still is not None and still.status == "active"


# ---------------------------------------------------------------- 全链路


class ScriptedLLM:
    """按请求次数动态生成响应的假主模型（可读取上一轮工具结果决定下一步）。"""

    def __init__(self, responders: list[Any]) -> None:
        self._responders = list(responders)
        self.model = "fake-main"
        self.requests: list[dict[str, Any]] = []

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> ChatResponse:
        """主循环走流式接口，这里不应被调用。"""
        raise NotImplementedError

    async def astream(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        """按 responder 生成响应并记录请求参数。"""
        message_list = list(messages)
        self.requests.append(
            {
                "messages": message_list,
                "tools": tools,
                "tool_choice": tool_choice,
            }
        )
        responder = self._responders.pop(0)
        response: ChatResponse = responder(message_list)
        if response.content:
            yield ChatDelta(content=response.content)
        yield ChatStreamEnd(response)

    async def aclose(self) -> None:
        """释放资源（空操作）。"""
        return None


class StaticCompleteLLM:
    """只实现 complete 的假拆解模型（返回固定 JSON 文本）。"""

    def __init__(self, content: str) -> None:
        self.content = content
        self.model = "fake-decompose"
        self.requests: list[dict[str, Any]] = []

    async def complete(
        self,
        messages: Sequence[Message],
        **kwargs: Any,
    ) -> ChatResponse:
        """记录请求并返回固定拆解文本。"""
        self.requests.append({"messages": list(messages), **kwargs})
        return ChatResponse(content=self.content)

    async def astream(
        self,
        messages: Sequence[Message],
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        """拆解不流失。"""
        raise NotImplementedError
        yield  # pragma: no cover

    async def aclose(self) -> None:
        """释放资源（空操作）。"""
        return None


def _last_tool_data(messages: Sequence[Message]) -> dict[str, Any]:
    """取出最后一条 tool 消息的受控信封 data 字段。"""
    tool_messages = [message for message in messages if message.get("role") == "tool"]
    assert tool_messages, "需要前一轮工具结果"
    envelope = json.loads(tool_messages[-1]["content"])
    assert envelope["status"] == "ok"
    return envelope["data"]


def test_loop_create_plan_update_steps_and_finish_task_end_to_end() -> None:
    """端到端：主模型 create_plan -> 拆解 LLM -> start/complete -> finish_task 放行。"""
    store = InMemoryPlanStore()
    decompose_llm = StaticCompleteLLM(
        json.dumps(
            {
                "steps": [
                    {
                        "id": "step-1",
                        "objective": "查询门店",
                        "depends_on": [],
                        "success_criteria": ["拿到门店列表"],
                    }
                ]
            },
            ensure_ascii=False,
        )
    )
    chain = build_toolchain(
        options=ToolchainOptions(
            include_local=True,
            include_mcp=False,
            plan_store=store,
            plan_llm=decompose_llm,
            trace_id="trace-e2e",
        )
    )

    state: dict[str, str] = {}

    def create_responder(_messages: Sequence[Message]) -> ChatResponse:
        return _tool_response(
            "call-create",
            "create_plan",
            json.dumps({"goal": "完成点单", "constraints": ["只读"]}),
        )

    def start_responder(messages: Sequence[Message]) -> ChatResponse:
        plan_id = _last_tool_data(messages)["plan_id"]
        state["plan_id"] = plan_id
        return _tool_response(
            "call-start",
            "update_plan_step",
            json.dumps(
                {"plan_id": plan_id, "step_id": "step-1", "action": "start"}
            ),
        )

    def complete_responder(_messages: Sequence[Message]) -> ChatResponse:
        return _tool_response(
            "call-complete",
            "update_plan_step",
            json.dumps(
                {
                    "plan_id": state["plan_id"],
                    "step_id": "step-1",
                    "action": "complete",
                    "observation": "拿到门店列表",
                }
            ),
        )

    def finish_responder(_messages: Sequence[Message]) -> ChatResponse:
        return _tool_response(
            "call-finish",
            "finish_task",
            json.dumps(
                {
                    "message": "点单完成",
                    "artifact": {"plan_id": state["plan_id"]},
                }
            ),
        )

    main_llm = ScriptedLLM(
        [create_responder, start_responder, complete_responder, finish_responder]
    )
    agent = AgentLoop(
        main_llm,
        chain.snapshot,
        chain.runtime,
        chain.context,
        options=AgentLoopOptions(
            system_prompt=BASE_PROMPT,
            hooks=AgentHooks(
                context_transforms=(
                    make_plan_context_transform(store, trace_id="trace-e2e"),
                )
            ),
        ),
    )

    outcome = asyncio.run(agent.run("帮我点咖啡"))

    assert outcome.completed is True
    assert outcome.artifact == {"plan_id": state["plan_id"]}
    assert len(main_llm.requests) == 4
    assert len(decompose_llm.requests) == 1
    assert "完成点单" in decompose_llm.requests[0]["messages"][1]["content"]

    # 第 2 轮（create_plan 成功后）进度卡进入 system 前缀
    second_system = main_llm.requests[1]["messages"][0]["content"]
    assert PLAN_CONTEXT_HEADER in second_system
    assert state["plan_id"] in second_system
    assert "可执行步骤：" in second_system

    plan = store.get_plan(state["plan_id"])
    assert plan is not None
    assert plan.status == "completed"
    assert plan.steps[0].status == "completed"
    assert plan.steps[0].observations == ["拿到门店列表"]
    assert [event.event_type for event in store.list_events(plan.plan_id)] == [
        "created",
        "step_started",
        "step_completed",
        "plan_completed",
    ]
