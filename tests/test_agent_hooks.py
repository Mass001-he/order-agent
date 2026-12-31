"""AgentLoop 阶段钩子测试：上下文变换链、业务上下文注入与上下文预算变换。"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any

import pytest

from order_agent.agent import (
    AgentHooks,
    AgentLoop,
    AgentLoopOptions,
    append_system_context,
    apply_context_transforms,
)
from order_agent.agent.context_budget import (
    COMPACTION_REASON,
    compact_tool_messages,
    make_context_budget_transform,
)
from order_agent.agent.contracts import RoundContext
from order_agent.audit import DecisionAuditor, DecisionRecord
from order_agent.llm.contracts import (
    ChatResponse,
    ChatStreamEnd,
    Message,
    StreamEvent,
    ToolCallRequest,
)
from order_agent.runtime.contracts import ExecutionContext
from order_agent.runtime.executor import ToolRuntime
from order_agent.runtime.registry import ToolRegistry, ToolSnapshot
from order_agent.toolchain import ToolchainOptions, build_toolchain
from order_agent.tools.local import build_local_tools

# ---------------------------------------------------------------- 装配辅助


class FakeLLM:
    """按预设顺序返回响应的假 LLM（记录每次请求的 messages）。"""

    def __init__(self, responses: list[ChatResponse]) -> None:
        self._responses = list(responses)
        self.model = "fake-model"
        self.requests: list[dict[str, Any]] = []

    async def complete(
        self,
        messages: Sequence[Message],
        **kwargs: Any,
    ) -> ChatResponse:  # pragma: no cover - 主循环走流式接口
        """主循环走 astream，不应调用 complete。"""
        raise AssertionError("主循环不应调用 complete")

    async def astream(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        """记录请求参数并产出预设响应。"""
        self.requests.append(
            {"messages": list(messages), "tools": tools, "tool_choice": tool_choice}
        )
        yield ChatStreamEnd(self._responses.pop(0))

    async def aclose(self) -> None:
        """释放资源（空操作）。"""
        return None


def _snapshot() -> ToolSnapshot:
    """构造只挂本地工具的快照。"""
    tools = build_local_tools()
    registry = ToolRegistry()
    for tool in tools:
        registry.register(tool)
    routes = {tool.name: tool.version for tool in tools}
    return registry.snapshot(routes, {name: True for name in routes})


def _round_ctx(round_no: int = 1) -> RoundContext:
    """构造一轮推理上下文（供上下文变换链入参使用）。"""
    snapshot = _snapshot()
    return RoundContext(
        snapshot=snapshot,
        tools=snapshot.provider_tools(),
        context=ExecutionContext(
            user_id="cust-1001",
            tenant_id="demo-tenant",
            permissions=frozenset({"profile:read"}),
            trace_id="trace-hook",
            round_no=round_no,
        ),
    )


class _RecordingDecisionSink:
    """记录决策审计记录的测试落点。"""

    def __init__(self) -> None:
        self.records: list[DecisionRecord] = []

    def record(self, record: DecisionRecord) -> None:
        """追加一条决策记录。"""
        self.records.append(record)


def _tool_history() -> list[Message]:
    """构造含两条大 tool 回执的对话历史（assistant tool_calls 与回执成对）。"""
    return [
        {"role": "system", "content": "sys"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "local_fs_read", "arguments": "{}"},
                },
                {
                    "id": "c2",
                    "type": "function",
                    "function": {"name": "local_fs_read", "arguments": "{}"},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "a" * 1000},
        {"role": "tool", "tool_call_id": "c2", "content": "b" * 1000},
    ]


# ---------------------------------------------------------------- 上下文变换链


def test_context_transform_chain_is_ordered_and_isolates_history() -> None:
    """变换链按序串行（前一个输出是后一个输入），且 hook 改入参不污染持久历史。"""
    history: list[Message] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
    ]
    seen_second: list[list[Any]] = []

    def first(messages: Sequence[Message], ctx: RoundContext) -> list[Message]:
        # 直接改入参 dict：runner 已做隔离拷贝，不应影响持久历史
        messages[1]["content"] = "mutated-by-hook"  # type: ignore[assignment]
        return [
            *messages,
            {"role": "user", "content": f"round-{ctx.context.round_no}"},
        ]

    def second(messages: Sequence[Message], _ctx: RoundContext) -> list[Message]:
        seen_second.append([message.get("content") for message in messages])
        return list(messages)

    result = asyncio.run(
        apply_context_transforms((first, second), history, _round_ctx(2))
    )

    assert [message.get("content") for message in result] == [
        "sys",
        "mutated-by-hook",
        "round-2",
    ]
    assert seen_second == [["sys", "mutated-by-hook", "round-2"]]
    assert history == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
    ]


def test_context_transform_supports_async_callable() -> None:
    """上下文变换钩子支持 async 可调用对象。"""
    history: list[Message] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
    ]

    async def async_transform(
        messages: Sequence[Message], _ctx: RoundContext
    ) -> list[Message]:
        await asyncio.sleep(0)
        return append_system_context(messages, "async-card")

    result = asyncio.run(
        apply_context_transforms((async_transform,), history, _round_ctx())
    )

    assert result[0]["content"] == "sys\n\n[附加上下文]\nasync-card"
    assert history[0]["content"] == "sys"


def test_context_transform_failure_degrades_and_continues(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """单个变换抛异常或返回非法类型时降级跳过，后续变换照常执行。"""
    history: list[Message] = [{"role": "system", "content": "sys"}]

    def broken(_messages: Sequence[Message], _ctx: RoundContext) -> list[Message]:
        raise RuntimeError("hook boom")

    def invalid(_messages: Sequence[Message], _ctx: RoundContext) -> Any:
        return "not-a-message-list"

    def good(messages: Sequence[Message], _ctx: RoundContext) -> list[Message]:
        return append_system_context(messages, "ok")

    with caplog.at_level(logging.WARNING, logger="order_agent.agent.hooks"):
        result = asyncio.run(
            apply_context_transforms((broken, invalid, good), history, _round_ctx())
        )

    assert result[0]["content"] == "sys\n\n[附加上下文]\nok"
    assert caplog.text.count("context_transform_failed") == 2


# ---------------------------------------------------------------- Loop 集成


def test_agent_loop_runs_context_transforms_with_round_context() -> None:
    """每轮调模型前执行变换链：收到 RoundContext（轮次/信号/快照），请求视图不写历史。"""
    seen: list[tuple[int, bool, tuple[str, ...]]] = []

    def transform(
        messages: Sequence[Message], ctx: RoundContext
    ) -> list[Message]:
        seen.append(
            (
                ctx.context.round_no or 0,
                ctx.context.signal is not None,
                tuple(ctx.snapshot.tools.keys()),
            )
        )
        return append_system_context(messages, f"card-{ctx.context.round_no}")

    chain = build_toolchain(
        options=ToolchainOptions(include_local=True, include_mcp=False)
    )
    llm = FakeLLM(
        [
            ChatResponse(
                content=None,
                tool_calls=(
                    ToolCallRequest(
                        id="c1",
                        name="local_get_user_location",
                        arguments="{}",
                    ),
                ),
            ),
            ChatResponse(content="done"),
        ]
    )
    agent = AgentLoop(
        llm,
        chain.snapshot,
        chain.runtime,
        chain.context,
        options=AgentLoopOptions(
            system_prompt="sys",
            hooks=AgentHooks(context_transforms=(transform,)),
        ),
    )

    outcome = asyncio.run(agent.run("我在哪"))

    assert outcome.text == "done"
    assert [item[0] for item in seen] == [1, 2]
    assert all(item[1] for item in seen)
    assert "local_get_user_location" in seen[0][2]
    # 每轮请求视图都带本轮进度卡
    assert (
        llm.requests[0]["messages"][0]["content"]
        == "sys\n\n[附加上下文]\ncard-1"
    )
    assert (
        llm.requests[1]["messages"][0]["content"]
        == "sys\n\n[附加上下文]\ncard-2"
    )
    # 持久历史没有被写入进度卡
    for message in agent.messages:
        assert "card-" not in str(message.get("content", ""))


# ---------------------------------------------------------------- 上下文预算变换


def test_compact_tool_messages_compacts_oldest_without_dropping_messages() -> None:
    """预算压缩只改最旧 tool 消息 content，不删消息、保持配对。"""
    messages = _tool_history()
    compacted = compact_tool_messages(messages, max_chars=1500)

    assert len(compacted) == 1
    assert compacted[0].tool_call_id == "c1"
    assert compacted[0].tool_name == "local_fs_read"
    assert [message.get("role") for message in messages] == [
        "system",
        "assistant",
        "tool",
        "tool",
    ]
    first_payload = json.loads(messages[2]["content"])
    assert first_payload["status"] == "compacted"
    assert first_payload["meta"]["reason"] == COMPACTION_REASON
    assert messages[2]["tool_call_id"] == "c1"
    assert messages[3]["content"] == "b" * 1000
    # max_chars 为 None / <=0 时不压缩
    assert compact_tool_messages(_tool_history(), max_chars=None) == []
    assert compact_tool_messages(_tool_history(), max_chars=0) == []


def test_context_budget_transform_compacts_request_view_only() -> None:
    """预算变换只压缩本轮请求视图副本，不改写持久历史。"""
    history = _tool_history()
    transform = make_context_budget_transform(max_chars=1500)

    view = transform(history, _round_ctx(3))

    view_payload = json.loads(view[2]["content"])
    assert view_payload["status"] == "compacted"
    assert view[3]["content"] == "b" * 1000
    # 持久历史保持原样
    assert history[2]["content"] == "a" * 1000
    assert history[3]["content"] == "b" * 1000

    # 预算未启用（<=0）时是恒等变换（返回隔离副本）
    identity_view = make_context_budget_transform(max_chars=0)(history, _round_ctx())
    assert identity_view == history
    assert identity_view is not history


def test_context_budget_transform_audits_compaction_once_across_rounds() -> None:
    """同一 (tool_call_id, 压缩前摘要) 的压缩审计只落一次，避免每轮重复留证。"""
    sink = _RecordingDecisionSink()
    auditor = DecisionAuditor(sink)
    history = _tool_history()
    transform = make_context_budget_transform(
        max_chars=1500,
        trace_id="trace-budget",
        decision_auditor=auditor,
    )

    transform(history, _round_ctx(1))
    transform(history, _round_ctx(2))

    compactions = [
        record
        for record in sink.records
        if record.decision_point == "context_compaction"
    ]
    assert len(compactions) == 1
    assert compactions[0].reason_code == COMPACTION_REASON
    assert compactions[0].trace_id == "trace-budget"
    assert compactions[0].round_no == 1
    assert compactions[0].tool_call_id == "c1"
    assert compactions[0].before_digest != compactions[0].after_digest
