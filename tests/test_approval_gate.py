"""落库审批链路测试：StoreBackedGate + ToolRuntime 凭证消费 + AgentLoop 异步审批。"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest

from order_agent.agent.loop import AgentLoop
from order_agent.agent.options import AgentLoopOptions
from order_agent.approvals import (
    ApprovalPending,
    ApprovalRequest,
    GateDecisionInfo,
    InMemoryApprovalStore,
    SqliteApprovalStore,
    StoreBackedGate,
    args_digest,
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
    ToolCall,
)
from order_agent.runtime.executor import ToolRuntime
from order_agent.runtime.policy import ToolPolicy
from order_agent.runtime.registry import ToolDefinition, ToolRegistry
from order_agent.tools import build_fs_tools
from order_agent.tools.shell import (
    SHELL_PERMISSION,
    ShellExecResult,
    ShellSpawnContext,
    build_shell_tools,
)

# ---------------------------------------------------------------- 假件


class FakeOperations:
    """记录命令的假执行后端。"""

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def exec(
        self, spawn: ShellSpawnContext, *, timeout_s: float
    ) -> ShellExecResult:
        """记录命令并返回成功结果。"""
        self.calls.append(spawn.command)
        return ShellExecResult(
            exit_code=0,
            output=f"ran:{spawn.command}",
            timed_out=False,
            duration_ms=1,
        )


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
        """按预设顺序返回响应。"""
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
        """按预设顺序以流式事件返回响应。"""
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


@dataclass
class _ShellEnv:
    """一套 shell 运行时环境。"""

    ops: FakeOperations
    snapshot: Any
    runtime: ToolRuntime
    context: ExecutionContext


@pytest.fixture(params=["sqlite", "memory"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Any]:
    """两种审批存储实现跑同一套链路测试。"""
    if request.param == "sqlite":
        instance = SqliteApprovalStore(tmp_path / "approvals.db")
        yield instance
        instance.close()
    else:
        yield InMemoryApprovalStore()


def _text_response(text: str) -> ChatResponse:
    return ChatResponse(content=text)


def _tool_response(call_id: str, name: str, arguments: str) -> ChatResponse:
    return ChatResponse(
        content=None,
        tool_calls=(ToolCallRequest(id=call_id, name=name, arguments=arguments),),
    )


def _shell_tool(tmp_path: Path) -> ToolDefinition:
    return build_shell_tools(operations=FakeOperations(), workspace=tmp_path)[0]


def _shell_env(store: Any, tmp_path: Path) -> _ShellEnv:
    """装配只挂 local_shell 的运行时环境（store 可为 None）。"""
    ops = FakeOperations()
    tool = build_shell_tools(operations=ops, workspace=tmp_path)[0]
    registry = ToolRegistry()
    registry.register(tool)
    routes = {tool.name: tool.version}
    snapshot = registry.snapshot(routes, {tool.name: True})
    runtime = ToolRuntime(
        {tool.name: True},
        set(),
        approval_store=store,
    )
    context = ExecutionContext(
        user_id="cust-1001",
        tenant_id="demo-tenant",
        permissions=frozenset({SHELL_PERMISSION}),
        trace_id="trace-1",
    )
    return _ShellEnv(ops=ops, snapshot=snapshot, runtime=runtime, context=context)


def _approve_all(
    store: Any,
    args: dict[str, Any],
    *,
    channels: tuple[str, ...] = ("approval", "confirmation"),
    tool_name: str = "local_shell",
    user_id: str = "cust-1001",
    tenant_id: str = "demo-tenant",
    trace_id: str = "trace-1",
) -> None:
    """预先为某组参数写入并批准若干通道的凭证（默认属主 cust-1001）。"""
    for channel in channels:
        record = store.request(
            ApprovalRequest(
                trace_id=trace_id,
                user_id=user_id,
                tenant_id=tenant_id,
                tool_call_id="pre-approved",
                tool_name=tool_name,
                args=args,
                channel=channel,
            )
        )
        store.decide(record.id, approved=True, decided_by="tester")


# ---------------------------------------------------------------- 运行时凭证消费


def test_runtime_store_mode_denies_without_credentials(
    store: Any, tmp_path: Path
) -> None:
    """库内没有凭证时第一次闸门就拦下（APPROVAL_REQUIRED）。"""
    env = _shell_env(store, tmp_path)
    call = ToolCall(id="c1", name="local_shell", arguments={"command": "echo a"})

    result = asyncio.run(env.runtime.invoke(env.snapshot, call, env.context))

    assert result.is_error is True
    assert result.error is not None
    assert result.error.code == "APPROVAL_REQUIRED"
    assert env.ops.calls == []


def test_runtime_store_mode_requires_both_channels(store: Any, tmp_path: Path) -> None:
    """两条通道都要有凭证：先补确认再补审批，齐了才放行。"""
    env = _shell_env(store, tmp_path)
    args = {"command": "echo a"}
    call = ToolCall(id="c1", name="local_shell", arguments=args)
    _approve_all(store, args, channels=("confirmation",))

    missing_approval = asyncio.run(
        env.runtime.invoke(env.snapshot, call, env.context)
    )
    assert missing_approval.is_error is True
    assert missing_approval.error is not None
    assert missing_approval.error.code == "APPROVAL_REQUIRED"
    assert env.ops.calls == []

    _approve_all(store, args, channels=("approval",))
    allowed = asyncio.run(env.runtime.invoke(env.snapshot, call, env.context))
    assert allowed.is_error is False
    assert env.ops.calls == ["echo a"]
    # 功能点：runtime.invoke 出口是 RawToolResult（payload 为原始业务负载）
    assert allowed.payload["output"] == "ran:echo a"


def test_runtime_store_mode_blocks_replay(store: Any, tmp_path: Path) -> None:
    """凭证消费一次即失效：换 call_id 原样重调也被拒。"""
    env = _shell_env(store, tmp_path)
    args = {"command": "echo a"}
    _approve_all(store, args)

    first = asyncio.run(
        env.runtime.invoke(
            env.snapshot,
            ToolCall(id="c1", name="local_shell", arguments=args),
            env.context,
        )
    )
    assert first.is_error is False
    assert env.ops.calls == ["echo a"]

    replay = asyncio.run(
        env.runtime.invoke(
            env.snapshot,
            ToolCall(id="c2", name="local_shell", arguments=args),
            env.context,
        )
    )
    assert replay.is_error is True
    assert replay.error is not None
    assert replay.error.code == "APPROVAL_REQUIRED"
    assert env.ops.calls == ["echo a"]


def test_runtime_store_mode_rejects_changed_arguments(
    store: Any, tmp_path: Path
) -> None:
    """凭证绑定参数摘要：换参数即不匹配。"""
    env = _shell_env(store, tmp_path)
    _approve_all(store, {"command": "echo a"})

    result = asyncio.run(
        env.runtime.invoke(
            env.snapshot,
            ToolCall(id="c1", name="local_shell", arguments={"command": "echo b"}),
            env.context,
        )
    )

    assert result.is_error is True
    assert result.error is not None
    assert result.error.code == "APPROVAL_REQUIRED"
    assert env.ops.calls == []


def test_runtime_store_mode_requires_confirmation_channel(
    store: Any, tmp_path: Path
) -> None:
    """只有审批凭证、缺确认凭证时被闸门 7 拦下。"""
    env = _shell_env(store, tmp_path)
    args = {"command": "echo a"}
    _approve_all(store, args, channels=("approval",))

    result = asyncio.run(
        env.runtime.invoke(
            env.snapshot,
            ToolCall(id="c1", name="local_shell", arguments=args),
            env.context,
        )
    )

    assert result.is_error is True
    assert result.error is not None
    assert result.error.code == "CONFIRMATION_REQUIRED"
    assert env.ops.calls == []


# ---------------------------------------------------------------- 落库 gate


def test_gate_with_prompter_approves_and_records(
    store: Any, tmp_path: Path
) -> None:
    """同步批准：一次交互为两条通道各落一条 approved 记录。"""
    tool = _shell_tool(tmp_path)
    infos: list[GateDecisionInfo] = []

    def prompter(call: ToolCall, tool_def: ToolDefinition, info: GateDecisionInfo) -> bool:
        infos.append(info)
        return True

    gate = StoreBackedGate(
        store,
        user_id="cust-1001",
        tenant_id="demo-tenant",
        trace_id="trace-1",
        context_snapshot={"user_id": "cust-1001"},
        prompter=prompter,
        decided_by="cli:user",
    )
    call = ToolCall(id="c1", name="local_shell", arguments={"command": "ls -la"})

    assert gate(call, tool) is True
    assert len(infos) == 1
    info = infos[0]
    digest = args_digest(call.arguments)
    assert info.channels == ("approval", "confirmation")
    assert info.args_digest == digest
    assert info.classification == "read"
    assert info.matched_rule == "read-whitelist"
    assert len(info.records) == 2

    for channel in ("approval", "confirmation"):
        record = store.find_consumable(
            tool_name="local_shell",
            args_digest=digest,
            channel=channel,
            user_id="cust-1001",
            tenant_id="demo-tenant",
            trace_id="trace-1",
        )
        assert record is not None
        assert record.status == "approved"
        assert record.decided_by == "cli:user"
        assert record.trace_id == "trace-1"
        assert record.risk_level == "high"
        assert record.classification == "read"
        assert record.matched_rule == "read-whitelist"
        assert json.loads(record.context_json) == {"user_id": "cust-1001"}
    assert store.list_pending() == []


def test_gate_with_prompter_refusal_records_rejected(
    store: Any, tmp_path: Path
) -> None:
    """同步拒绝：两条记录都落成 rejected，不产生可用凭证。"""
    tool = _shell_tool(tmp_path)
    infos: list[GateDecisionInfo] = []

    def prompter(call: ToolCall, tool_def: ToolDefinition, info: GateDecisionInfo) -> bool:
        infos.append(info)
        return False

    gate = StoreBackedGate(
        store,
        user_id="cust-1001",
        tenant_id="demo-tenant",
        trace_id="trace-1",
        prompter=prompter,
    )
    call = ToolCall(id="c1", name="local_shell", arguments={"command": "ls -la"})

    assert gate(call, tool) is False
    for record in infos[0].records:
        stored = store.get(record.id)
        assert stored is not None
        assert stored.status == "rejected"
        assert stored.decided_by == "cli:user"
    assert (
        store.find_consumable(
            tool_name="local_shell",
            args_digest=args_digest(call.arguments),
            channel="approval",
            user_id="cust-1001",
            tenant_id="demo-tenant",
            trace_id="trace-1",
        )
        is None
    )


def test_gate_without_prompter_raises_pending(store: Any, tmp_path: Path) -> None:
    """异步模式：写入 pending 后抛 ApprovalPending；批准后重调直接放行。"""
    tool = _shell_tool(tmp_path)
    gate = StoreBackedGate(
        store,
        user_id="cust-1001",
        tenant_id="demo-tenant",
        trace_id="trace-1",
        context_snapshot={"user_id": "cust-1001"},
    )
    call = ToolCall(id="c1", name="local_shell", arguments={"command": "ls -la"})

    with pytest.raises(ApprovalPending) as exc_info:
        gate(call, tool)

    assert exc_info.value.tool_name == "local_shell"
    pending = store.list_pending(trace_id="trace-1")
    assert len(pending) == 2
    assert {record.channel for record in pending} == {"approval", "confirmation"}
    assert all(record.status == "pending" for record in pending)
    assert exc_info.value.record_id in {record.id for record in pending}

    for record in pending:
        store.decide(record.id, approved=True, decided_by="ops")

    # 同参重调：凭证已就绪，直接放行且不新建记录
    again = ToolCall(id="c2", name="local_shell", arguments={"command": "ls -la"})
    assert gate(again, tool) is True
    assert store.list_pending() == []


def test_gate_skips_channel_with_existing_credential(
    store: Any, tmp_path: Path
) -> None:
    """一条通道已有可用凭证时只询问另一条，落库后运行时两条都能消费。"""
    tool = _shell_tool(tmp_path)
    call = ToolCall(id="c1", name="local_shell", arguments={"command": "python x.py"})
    args = dict(call.arguments)
    _approve_all(store, args, channels=("confirmation",))

    infos: list[GateDecisionInfo] = []

    def prompter(call_: ToolCall, tool_def: ToolDefinition, info: GateDecisionInfo) -> bool:
        infos.append(info)
        return True

    gate = StoreBackedGate(
        store,
        user_id="cust-1001",
        tenant_id="demo-tenant",
        trace_id="trace-1",
        prompter=prompter,
    )

    assert gate(call, tool) is True
    assert len(infos) == 1
    assert infos[0].channels == ("approval",)
    assert infos[0].classification == "write"
    assert len(infos[0].records) == 1
    assert infos[0].records[0].channel == "approval"

    env = _shell_env(store, tmp_path)
    result = asyncio.run(env.runtime.invoke(env.snapshot, call, env.context))
    assert result.is_error is False
    assert env.ops.calls == ["python x.py"]


def test_gate_returns_true_without_prompt_when_credentials_ready(
    store: Any, tmp_path: Path
) -> None:
    """两条通道都已有可用凭证时不打扰人。"""
    tool = _shell_tool(tmp_path)
    call = ToolCall(id="c1", name="local_shell", arguments={"command": "ls"})
    _approve_all(store, dict(call.arguments))

    def prompter(call_: ToolCall, tool_def: ToolDefinition, info: GateDecisionInfo) -> bool:
        raise AssertionError("已有可用凭证时不应再询问")

    gate = StoreBackedGate(
        store,
        user_id="cust-1001",
        tenant_id="demo-tenant",
        trace_id="trace-1",
        prompter=prompter,
    )

    assert gate(call, tool) is True
    assert store.list_pending() == []


@pytest.mark.parametrize(
    ("user_id", "tenant_id", "trace_id"),
    [
        ("cust-2002", "demo-tenant", "trace-1"),
        ("cust-1001", "other-tenant", "trace-1"),
        ("cust-1001", "demo-tenant", "trace-2"),
    ],
)
def test_credentials_do_not_leak_across_identity_or_session(
    store: Any,
    tmp_path: Path,
    user_id: str,
    tenant_id: str,
    trace_id: str,
) -> None:
    """A 用户的已批凭证不会被其他用户/租户/会话复用：runtime 拒绝，gate 重新询问。"""
    tool = _shell_tool(tmp_path)
    call = ToolCall(id="c1", name="local_shell", arguments={"command": "ls"})
    _approve_all(store, dict(call.arguments))

    env = _shell_env(store, tmp_path)
    other_context = replace(
        env.context,
        user_id=user_id,
        tenant_id=tenant_id,
        trace_id=trace_id,
    )
    denied = asyncio.run(env.runtime.invoke(env.snapshot, call, other_context))
    assert denied.is_error is True
    assert denied.error is not None
    assert denied.error.code == "APPROVAL_REQUIRED"
    assert env.ops.calls == []

    prompted: list[str] = []

    def prompter(
        call_: ToolCall, tool_def: ToolDefinition, info: GateDecisionInfo
    ) -> bool:
        prompted.append(call_.id)
        return True

    gate = StoreBackedGate(
        store,
        user_id=user_id,
        tenant_id=tenant_id,
        trace_id=trace_id,
        prompter=prompter,
    )
    assert gate(call, tool) is True
    assert prompted == ["c1"]


def test_gate_returns_true_for_tool_without_gates(tmp_path: Path) -> None:
    """免审批的只读工具不落记录也不询问。"""
    store = InMemoryApprovalStore()
    fs_read = build_fs_tools(tmp_path)[0]

    def prompter(call_: ToolCall, tool_def: ToolDefinition, info: GateDecisionInfo) -> bool:
        raise AssertionError("免审批工具不应询问")

    gate = StoreBackedGate(
        store,
        user_id="cust-1001",
        tenant_id="demo-tenant",
        trace_id="trace-1",
        prompter=prompter,
    )
    call = ToolCall(id="c1", name="local_fs_read", arguments={"path": "a.txt"})

    assert gate(call, fs_read) is True
    assert store.list_pending() == []


def test_gate_records_only_approval_channel_for_write_tool(tmp_path: Path) -> None:
    """effect=write 的工具只走审批通道，落一条 approval 记录即可执行。"""
    store = InMemoryApprovalStore()
    handler_calls: list[dict[str, Any]] = []

    async def handler(
        params: Mapping[str, Any], context: ExecutionContext
    ) -> Mapping[str, Any]:
        handler_calls.append(dict(params))
        return {"ok": True, "data": None}

    tool = ToolDefinition(
        name="local_write",
        version="1.0.0",
        description="仅需审批的写工具",
        input_model=EmptyInput,
        output_model=McpToolOutput,
        handler=handler,
        policy=ToolPolicy(
            effect="write",
            risk="medium",
            permission="write:demo",
            timeout_s=1.0,
        ),
        source="local",
    )
    infos: list[GateDecisionInfo] = []
    gate = StoreBackedGate(
        store,
        user_id="u",
        tenant_id="t",
        trace_id="trace-w",
        prompter=lambda call_, tool_def, info: (infos.append(info) or True),
        decided_by="cli:user",
    )
    call = ToolCall(id="c1", name="local_write", arguments={})

    assert gate(call, tool) is True
    assert infos[0].channels == ("approval",)
    assert infos[0].classification is None

    registry = ToolRegistry()
    registry.register(tool)
    snapshot = registry.snapshot({"local_write": "1.0.0"}, {"local_write": True})
    runtime = ToolRuntime({"local_write": True}, set(), approval_store=store)
    context = ExecutionContext(
        user_id="u",
        tenant_id="t",
        permissions=frozenset({"write:demo"}),
        trace_id="trace-w",
    )
    result = asyncio.run(runtime.invoke(snapshot, call, context))
    assert result.is_error is False
    assert handler_calls == [{}]

    replay = asyncio.run(
        runtime.invoke(
            snapshot,
            ToolCall(id="c2", name="local_write", arguments={}),
            context,
        )
    )
    assert replay.is_error is True
    assert replay.error is not None
    assert replay.error.code == "APPROVAL_REQUIRED"


# ---------------------------------------------------------------- AgentLoop 异步审批


def test_loop_returns_approval_pending_and_executes_after_decision(
    tmp_path: Path,
) -> None:
    """无 prompter 的 gate 让 loop 回 APPROVAL_PENDING；外部批准后同参重调执行。"""
    store = InMemoryApprovalStore()
    env = _shell_env(store, tmp_path)
    gate = StoreBackedGate(
        store,
        user_id="cust-1001",
        tenant_id="demo-tenant",
        trace_id="trace-1",
        context_snapshot={"user_id": "cust-1001"},
    )
    llm = FakeLLM(
        [
            _tool_response("call-1", "local_shell", '{"command": "echo async"}'),
            _text_response("已提交审批，等待决定。"),
            _tool_response("call-2", "local_shell", '{"command": "echo async"}'),
            _text_response("命令已执行。"),
        ]
    )
    agent = AgentLoop(
        llm,
        env.snapshot,
        env.runtime,
        env.context,
        options=AgentLoopOptions(
            approver=gate,
            confirmer=gate,
            call_retry_budget=1,
        ),
    )

    first = asyncio.run(agent.run("帮我执行命令"))
    assert first.text == "已提交审批，等待决定。"
    assert env.ops.calls == []

    pending = store.list_pending(trace_id="trace-1")
    assert {record.channel for record in pending} == {"approval", "confirmation"}
    assert all(record.status == "pending" for record in pending)
    assert all(record.classification == "read" for record in pending)

    tool_messages = [
        m for m in llm.requests[1]["messages"] if m.get("role") == "tool"
    ]
    payload = json.loads(tool_messages[0]["content"])
    assert payload["status"] == "error"
    assert payload["error"]["code"] == "APPROVAL_PENDING"
    assert payload["error"]["retry_scope"] == "after_recovery"

    # 外部审批方批准两条 pending 记录
    for record in pending:
        store.decide(record.id, approved=True, decided_by="ops")

    second = asyncio.run(agent.run("再试一次"))
    assert second.text == "命令已执行。"
    assert env.ops.calls == ["echo async"]
    assert store.list_pending(trace_id="trace-1") == []

    executed = [
        m
        for m in llm.requests[3]["messages"]
        if m.get("role") == "tool" and m.get("tool_call_id") == "call-2"
    ]
    payload = json.loads(executed[0]["content"])
    assert payload["status"] == "ok"
    assert payload["data"]["exit_code"] == 0
    assert payload["data"]["output"] == "ran:echo async"


def test_approval_pending_does_not_consume_retry_budget(tmp_path: Path) -> None:
    """APPROVAL_PENDING 不计入同参重调预算：同参再调仍返回等待，而不是预算耗尽。"""
    store = InMemoryApprovalStore()
    env = _shell_env(store, tmp_path)
    gate = StoreBackedGate(
        store,
        user_id="cust-1001",
        tenant_id="demo-tenant",
        trace_id="trace-1",
    )
    llm = FakeLLM(
        [
            _tool_response("c1", "local_shell", '{"command": "echo x"}'),
            _tool_response("c2", "local_shell", '{"command": "echo x"}'),
            _text_response("等待审批。"),
        ]
    )
    agent = AgentLoop(
        llm,
        env.snapshot,
        env.runtime,
        env.context,
        options=AgentLoopOptions(
            approver=gate,
            confirmer=gate,
            call_retry_budget=1,
        ),
    )

    answer = asyncio.run(agent.run("执行"))

    assert answer.text == "等待审批。"
    assert env.ops.calls == []
    receipts = [
        m for m in llm.requests[2]["messages"] if m.get("role") == "tool"
    ]
    codes = [json.loads(m["content"])["error"]["code"] for m in receipts]
    assert codes == ["APPROVAL_PENDING", "APPROVAL_PENDING"]


def test_dual_channel_different_gates_must_both_approve(tmp_path: Path) -> None:
    """两个不同 gate 对象时，审批通过但确认被拒也不执行。"""
    env = _shell_env(None, tmp_path)
    llm = FakeLLM(
        [
            _tool_response("c1", "local_shell", '{"command": "echo x"}'),
            _text_response("已取消。"),
        ]
    )
    agent = AgentLoop(
        llm,
        env.snapshot,
        env.runtime,
        env.context,
        options=AgentLoopOptions(
            approver=lambda call, tool: True,
            confirmer=lambda call, tool: False,
        ),
    )

    asyncio.run(agent.run("执行"))

    assert env.ops.calls == []
    tool_messages = [
        m for m in llm.requests[1]["messages"] if m.get("role") == "tool"
    ]
    payload = json.loads(tool_messages[0]["content"])
    assert payload["status"] == "error"
    assert payload["error"]["code"] == "APPROVAL_REQUIRED"


def test_same_gate_object_is_prompted_once(tmp_path: Path) -> None:
    """同一 gate 对象同时承担两条通道时只交互一次。"""
    env = _shell_env(None, tmp_path)
    prompts: list[str] = []

    def gate(call: ToolCall, tool: ToolDefinition) -> bool:
        prompts.append(tool.name)
        return True

    llm = FakeLLM(
        [
            _tool_response("c1", "local_shell", '{"command": "echo x"}'),
            _text_response("已执行。"),
        ]
    )
    agent = AgentLoop(
        llm,
        env.snapshot,
        env.runtime,
        env.context,
        options=AgentLoopOptions(approver=gate, confirmer=gate),
    )

    answer = asyncio.run(agent.run("执行"))

    assert answer.text == "已执行。"
    assert prompts == ["local_shell"]
    assert env.ops.calls == ["echo x"]
