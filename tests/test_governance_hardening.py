"""统一治理 / 双审计 / trace 加固链路回归测试（P0-P1 修复）。

覆盖功能点：
- ToolDispatcher 默认 ResultGovernor 装配 dispatcher 自己的审计器与 trace；
- 决策审计 fail-closed 的观测（error span）与 spool 补偿语义（fail-closed 不入 spool）；
- dispatcher 捕获 DecisionAuditError 转为受控错误回执（保持 tool_call 与回执成对）；
- ResultGovernor 截断严格不超限、controlled_size 统一、verdict 口径、兜底审计；
- round_no 经 ExecutionContext 透传决策审计 / 执行审计 / trace；
- 审批/确认放行决策与 runtime 唯一 gate_check ALLOWED 决策的绑定（不重复 allow）；
- 需要审批/确认时无条件先跑预检（预检失败不触发审批交互）；
- InMemoryTraceSink 容量上限、ExecutionAuditor start/end span 与 spool flush；
- AgentLoop 异常终止补 termination 决策/span、决策审计写失败降级不破坏主流程；
- CLI trace 导出与决策审计 spool 路径派生。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import AsyncIterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from order_agent.agent import AgentLoop, AgentLoopOptions
from order_agent.agent.contracts import CODE_LLM_ERROR
from order_agent.agent.emitter import EventEmitter
from order_agent.agent.tool_dispatch import ToolDispatcher
from order_agent.approvals import ApprovalRequest, InMemoryApprovalStore
from order_agent.audit.contracts import (
    DecisionAuditError,
    DecisionRecord,
    ExecutionRecord,
)
from order_agent.audit.decision import DecisionAuditor
from order_agent.audit.execution import ExecutionAuditor
from order_agent.audit.spool import AuditSpool, derive_decision_spool_path
from order_agent.audit.store import InMemoryAuditStore
from order_agent.config import Settings
from order_agent.governance import (
    GovernanceStack,
    build_governance,
    export_trace_dump,
)
from order_agent.llm.contracts import (
    ChatDelta,
    ChatResponse,
    ChatStreamEnd,
    Message,
    StreamEvent,
)
from order_agent.llm.errors import LLMError
from order_agent.runtime.contracts import (
    ExecutionContext,
    McpToolOutput,
    StrictModel,
    ToolCall,
)
from order_agent.runtime.executor import ToolRuntime
from order_agent.runtime.governor import (
    RESULT_TOO_LARGE,
    TRUNCATION_MARKER,
    ResultGovernor,
)
from order_agent.runtime.policy import ToolPolicy
from order_agent.runtime.registry import ToolDefinition, ToolRegistry
from order_agent.runtime.results import (
    RESULT_GOVERNANCE_FAILED,
    RawToolResult,
    error_result,
    ok_result,
)
from order_agent.trace.contracts import (
    SPAN_DECISION,
    SPAN_EXECUTION_ATTEMPT,
    SPAN_RESULT_GOVERNANCE,
    SPAN_TERMINATION,
    InMemoryTraceSink,
    NoopTraceSink,
)

# ---------------------------------------------------------------- 假件


class RecordingDecisionSink:
    """记录所有决策审计记录的假落点。"""

    def __init__(self) -> None:
        self.records: list[DecisionRecord] = []

    def record(self, record: DecisionRecord) -> None:
        """追加一条决策记录。"""
        self.records.append(record)


class FlakyDecisionSink(RecordingDecisionSink):
    """可切换故障的决策审计落点（fail=True 时写失败）。"""

    def __init__(self) -> None:
        super().__init__()
        self.fail = True

    def record(self, record: DecisionRecord) -> None:
        """fail=True 时抛异常模拟落库失败。"""
        if self.fail:
            raise RuntimeError("decision audit sink down")
        super().record(record)


class RecordingExecutionSink:
    """记录所有执行审计记录的假落点。"""

    def __init__(self) -> None:
        self.records: list[ExecutionRecord] = []

    def record(self, record: ExecutionRecord) -> None:
        """追加一条执行记录。"""
        self.records.append(record)


class FlakyExecutionSink(RecordingExecutionSink):
    """可切换故障的执行审计落点（fail=True 时写失败）。"""

    def __init__(self) -> None:
        super().__init__()
        self.fail = True

    def record(self, record: ExecutionRecord) -> None:
        """fail=True 时抛异常模拟落库失败。"""
        if self.fail:
            raise RuntimeError("execution audit sink down")
        super().record(record)


class MenuQuery(StrictModel):
    """测试用的工具入参模型。"""

    store: str


class RecordingHandler:
    """记录调用参数的假处理器。"""

    def __init__(self) -> None:
        self.calls: list[Mapping[str, Any]] = []

    async def __call__(
        self,
        params: Mapping[str, Any],
        context: ExecutionContext,
    ) -> Mapping[str, Any]:
        """记录参数并返回成功结果。"""
        self.calls.append(params)
        return {"ok": True}


class FakeLLM:
    """实现 LLMProvider 协议的假客户端（支持预设异常）。"""

    def __init__(self, responses: list[ChatResponse | Exception]) -> None:
        self._responses = list(responses)
        self.model = "fake-model"

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> ChatResponse:
        """按预设顺序返回响应。"""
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
        """按预设顺序以流式事件返回响应；预设异常则抛出。"""
        result = self._responses.pop(0)
        if isinstance(result, Exception):
            raise result
        if result.content:
            yield ChatDelta(content=result.content)
        yield ChatStreamEnd(result)

    async def aclose(self) -> None:
        """释放资源。"""
        return None


class RecordingRuntime:
    """假运行时：记录调用参数，可模拟 invoke 抛决策审计异常。"""

    def __init__(self, *, raise_audit_error: bool = False) -> None:
        self.invocations: list[dict[str, Any]] = []
        self.preflights: list[ToolCall] = []
        self._raise_audit_error = raise_audit_error

    async def preflight(
        self,
        snapshot: Any,
        call: ToolCall,
        context: ExecutionContext,
    ) -> RawToolResult | None:
        """记录预检调用并放行。"""
        self.preflights.append(call)
        return None

    async def invoke(
        self,
        snapshot: Any,
        call: ToolCall,
        context: ExecutionContext,
        *,
        approval_decision_id: str = "",
        confirmation_decision_id: str = "",
    ) -> RawToolResult:
        """记录 invoke 关键字参数；按开关抛 DecisionAuditError 或返回成功。"""
        self.invocations.append(
            {
                "call": call,
                "context": context,
                "approval_decision_id": approval_decision_id,
                "confirmation_decision_id": confirmation_decision_id,
            }
        )
        if self._raise_audit_error:
            raise DecisionAuditError("decision audit write failed")
        tool = snapshot.tools.get(call.name)
        return ok_result(call, tool, {"ok": True})


# ---------------------------------------------------------------- 装配辅助


def _policy(**overrides: Any) -> ToolPolicy:
    """构造一个测试用的 ToolPolicy。"""
    kwargs: dict[str, Any] = {
        "effect": "read",
        "risk": "low",
        "permission": "menu:read",
        "timeout_s": 5.0,
    }
    kwargs.update(overrides)
    return ToolPolicy(**kwargs)


def _tool(handler: Any = None, **overrides: Any) -> ToolDefinition:
    """构造一个测试用的 ToolDefinition。"""
    kwargs: dict[str, Any] = {
        "name": "get_menu",
        "version": "1.0.0",
        "description": "查询门店菜单",
        "input_model": MenuQuery,
        "output_model": McpToolOutput,
        "handler": handler or RecordingHandler(),
        "policy": _policy(),
    }
    kwargs.update(overrides)
    return ToolDefinition(**kwargs)


def _snapshot(tool: ToolDefinition) -> Any:
    """用真实注册表生成快照。"""
    registry = ToolRegistry()
    registry.register(tool)
    return registry.snapshot({tool.name: tool.version}, {tool.name: True})


def _call(**overrides: Any) -> ToolCall:
    """构造一次工具调用。"""
    kwargs: dict[str, Any] = {
        "id": "call-1",
        "name": "get_menu",
        "arguments": {"store": "A"},
    }
    kwargs.update(overrides)
    return ToolCall(**kwargs)


def _context(
    *,
    permissions: frozenset[str] = frozenset({"menu:read"}),
    trace_id: str = "trace-1",
    round_no: int | None = None,
    user_id: str = "u-1",
    tenant_id: str = "t-1",
) -> ExecutionContext:
    """构造一个执行上下文。"""
    return ExecutionContext(
        user_id=user_id,
        tenant_id=tenant_id,
        permissions=permissions,
        trace_id=trace_id,
        round_no=round_no,
    )


def _sha256(text: str) -> str:
    """与 ResultGovernor 一致的 sha256 摘要口径。"""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _json_dumps(value: Any) -> str:
    """与 ResultGovernor 一致的 JSON 序列化口径。"""
    return json.dumps(value, ensure_ascii=False, default=str)


# ---------------------------------------------------------------- P0-1 默认治理装配


def test_dispatcher_default_governor_uses_own_auditors() -> None:
    """功能点：默认 ResultGovernor 必须装配 dispatcher 自己的决策审计器与 trace。"""
    trace = InMemoryTraceSink()
    decision_sink = RecordingDecisionSink()
    auditor = DecisionAuditor(decision_sink, trace)
    dispatcher = ToolDispatcher(
        RecordingRuntime(), decision_auditor=auditor, trace=trace
    )

    assert dispatcher._governor._decision_auditor is auditor  # noqa: SLF001
    assert dispatcher._governor._trace_sink is trace  # noqa: SLF001

    tool = _tool()
    context = _context(trace_id="trace-g")
    results = asyncio.run(
        dispatcher.dispatch(
            [_call()],
            _snapshot(tool),
            context,
            EventEmitter(None, trace_id="trace-g"),
            round_no=2,
        )
    )

    assert len(results) == 1
    governance = [
        r for r in decision_sink.records if r.decision_point == "result_governance"
    ]
    assert len(governance) == 1
    assert governance[0].trace_id == "trace-g"
    assert governance[0].round_no == 2


# ---------------------------------------------------------------- P0-2 fail-closed 与配对


def test_decision_auditor_fail_closed_emits_error_span_and_skips_spool() -> None:
    """功能点：fail-closed 写失败仍打 error span，且不把未放行动作写进 spool。"""
    sink = FlakyDecisionSink()
    trace = InMemoryTraceSink()
    spool = AuditSpool()
    auditor = DecisionAuditor(sink, trace, spool=spool)

    with pytest.raises(DecisionAuditError):
        auditor.emit(
            decision_point="gate_check",
            actor="gate",
            verdict="allow",
            trace_id="trace-f",
            tool_name="get_menu",
            risk="high",
            effect="read",
        )

    assert len(spool) == 0
    spans = trace.spans(name=SPAN_DECISION)
    assert len(spans) == 1
    assert spans[0].status == "error"
    assert spans[0].attributes["audit_write_failed"] is True


def test_decision_auditor_low_risk_degrades_to_spool_and_flushes() -> None:
    """功能点：低风险写失败降级入 spool，下一次 emit 开头自动补写。"""
    sink = FlakyDecisionSink()
    trace = InMemoryTraceSink()
    spool = AuditSpool()
    auditor = DecisionAuditor(sink, trace, spool=spool)

    first = auditor.emit(
        decision_point="gate_check",
        actor="gate",
        verdict="block",
        reason_code="BLOCKED_LOW",
        risk="low",
        effect="read",
    )
    assert len(spool) == 1
    assert trace.spans(name=SPAN_DECISION)[0].status == "error"
    assert trace.spans(name=SPAN_DECISION)[0].attributes["audit_write_failed"] is True

    sink.fail = False
    second = auditor.emit(
        decision_point="gate_check",
        actor="gate",
        verdict="allow",
        reason_code="ALLOWED",
        risk="low",
        effect="read",
    )

    assert len(spool) == 0
    assert [r.decision_id for r in sink.records] == [
        first.decision_id,
        second.decision_id,
    ]


def test_dispatcher_turns_decision_audit_error_into_controlled_receipt() -> None:
    """功能点：决策审计 fail-closed 不抛穿 dispatch，同批调用均得受控错误回执。"""
    runtime = RecordingRuntime(raise_audit_error=True)
    dispatcher = ToolDispatcher(runtime, decision_auditor=DecisionAuditor())
    tool = _tool()
    events: list[Any] = []

    results = asyncio.run(
        dispatcher.dispatch(
            [_call(id="c1"), _call(id="c2")],
            _snapshot(tool),
            _context(trace_id="trace-d"),
            EventEmitter(events.append, trace_id="trace-d"),
            round_no=1,
        )
    )

    assert len(results) == 2
    for result in results:
        assert result.controlled.is_error is True
        assert result.controlled.error is not None
        assert result.controlled.error.code == "DECISION_AUDIT_FAILED"
        envelope = json.loads(result.controlled.content)
        assert envelope["status"] == "error"
        assert envelope["error"]["code"] == "DECISION_AUDIT_FAILED"

    starts = [e for e in events if e.type == "tool_execution_start"]
    ends = [e for e in events if e.type == "tool_execution_end"]
    assert len(starts) == 2
    assert len(ends) == 2
    assert [e.tool_call_id for e in ends] == ["c1", "c2"]


# ---------------------------------------------------------------- P0-3 结果治理截断


def test_governor_truncation_stays_within_limit_with_escaping() -> None:
    """功能点：转义字符膨胀下，截断后的信封严格 <= limit 且 controlled_size 统一。"""
    decision_sink = RecordingDecisionSink()
    trace = InMemoryTraceSink()
    auditor = DecisionAuditor(decision_sink, trace)
    governor = ResultGovernor(default_max_result_chars=512, decision_auditor=auditor, trace_sink=trace)
    tool = _tool(policy=_policy(max_result_chars=512))
    raw = ok_result(_call(), tool, {"blob": ('a"b\\c\n' * 200)})

    governed = governor.govern(
        raw,
        policy=tool.policy,
        trace_id="trace-t",
        user_id="u-1",
        tenant_id="t-1",
        round_no=3,
    )

    controlled = governed.controlled
    record = governed.record
    assert controlled.truncated is True
    assert controlled.governance_action == "truncate"
    assert len(controlled.content) <= 512
    envelope = json.loads(controlled.content)
    assert envelope["status"] == "ok"
    assert isinstance(envelope["data"], str)
    assert envelope["data"].endswith(TRUNCATION_MARKER)
    assert envelope["meta"]["truncated"] is True
    # 功能点：controlled_size 与 controlled_body 序列化长度一致
    expected_body = _json_dumps(envelope["data"])
    assert record.controlled_size == len(expected_body)
    assert controlled.controlled_size == record.controlled_size
    assert envelope["meta"]["sizes"]["controlled"] == record.controlled_size
    assert record.controlled_digest == _sha256(expected_body)
    # 功能点：治理决策 verdict 口径（truncate -> transform）与 round_no 透传
    gov = [
        r for r in decision_sink.records if r.decision_point == "result_governance"
    ]
    assert len(gov) == 1
    assert gov[0].verdict == "transform"
    assert gov[0].round_no == 3
    assert gov[0].decision_id == record.decision_id
    spans = trace.spans(name=SPAN_RESULT_GOVERNANCE)
    assert len(spans) == 1
    assert spans[0].status == "ok"
    assert spans[0].round_no == 3
    assert spans[0].decision_id == record.decision_id
    assert spans[0].attributes["action"] == "truncate"


def test_governor_error_message_truncation_stays_within_limit() -> None:
    """功能点：失败结果只截断 message，保留 code/retry_scope 且信封不超限。"""
    trace = InMemoryTraceSink()
    governor = ResultGovernor(
        default_max_result_chars=512,
        decision_auditor=DecisionAuditor(None, trace),
        trace_sink=trace,
    )
    tool = _tool(policy=_policy(max_result_chars=512))
    raw = error_result(
        _call(),
        tool,
        "TOOL_FAILED",
        ('bad "quote" \\ slash\nline ' * 100),
        retry_scope="same_args",
    )

    governed = governor.govern(raw, policy=tool.policy, round_no=2)

    controlled = governed.controlled
    record = governed.record
    assert controlled.is_error is True
    assert controlled.truncated is True
    assert controlled.error is not None
    assert controlled.error.code == "TOOL_FAILED"
    assert controlled.error.retry_scope == "same_args"
    assert controlled.error.message.endswith(TRUNCATION_MARKER)
    assert len(controlled.content) <= 512
    envelope = json.loads(controlled.content)
    expected_error = {
        "code": envelope["error"]["code"],
        "message": envelope["error"]["message"],
        "retry_scope": envelope["error"]["retry_scope"],
    }
    assert expected_error["retry_scope"] == "same_args"
    assert record.controlled_size == len(_json_dumps(expected_error))
    assert record.truncated is True
    assert record.action == "truncate"


def test_governor_reject_overflow_uses_reject_verdict() -> None:
    """功能点：超限拒收回落 RESULT_TOO_LARGE，治理决策 verdict=reject。"""
    decision_sink = RecordingDecisionSink()
    governor = ResultGovernor(decision_auditor=DecisionAuditor(decision_sink))
    tool = _tool(
        policy=_policy(max_result_chars=512, result_overflow="reject")
    )
    raw = ok_result(_call(), tool, {"blob": "x" * 2000})

    governed = governor.govern(raw, policy=tool.policy, round_no=1)

    controlled = governed.controlled
    record = governed.record
    assert controlled.is_error is True
    assert controlled.error is not None
    assert controlled.error.code == RESULT_TOO_LARGE
    assert controlled.truncated is False
    assert record.action == "reject"
    assert controlled.governance_action == "reject"
    assert controlled.controlled_size == len(
        _json_dumps(controlled.error.model_dump())
    )
    gov = [
        r for r in decision_sink.records if r.decision_point == "result_governance"
    ]
    assert len(gov) == 1
    assert gov[0].verdict == "reject"
    assert gov[0].reason_code == RESULT_TOO_LARGE


def test_governor_truncation_falls_back_to_reject_when_marker_not_fit() -> None:
    """功能点：信封本身放不下截断标记时，回退为拒收（fail-closed）。"""
    long_name = "get_" + "x" * 400
    raw = ok_result(_call(name=long_name), None, {"blob": "y" * 2000})
    governor = ResultGovernor(default_max_result_chars=512)

    governed = governor.govern(raw)

    assert governed.controlled.is_error is True
    assert governed.controlled.error is not None
    assert governed.controlled.error.code == RESULT_TOO_LARGE
    assert governed.record.action == "reject"
    assert governed.controlled.truncated is False


def test_governance_failed_records_reject_decision_and_span() -> None:
    """功能点：治理异常兜底补一条 result_governance/reject 决策并回填 decision_id。"""
    decision_sink = RecordingDecisionSink()
    trace = InMemoryTraceSink()
    governor = ResultGovernor(
        decision_auditor=DecisionAuditor(decision_sink, trace),
        trace_sink=trace,
    )
    broken = RawToolResult(
        tool_call_id="c1", tool_name="get_menu", is_error=True, error=None
    )

    governed = governor.govern(
        broken, trace_id="trace-g", user_id="u-1", tenant_id="t-1", round_no=2
    )

    assert governed.controlled.is_error is True
    assert governed.controlled.error is not None
    assert governed.controlled.error.code == RESULT_GOVERNANCE_FAILED
    gov = [
        r for r in decision_sink.records if r.decision_point == "result_governance"
    ]
    assert len(gov) == 1
    assert gov[0].verdict == "reject"
    assert gov[0].reason_code == RESULT_GOVERNANCE_FAILED
    assert gov[0].round_no == 2
    assert governed.record.decision_id == gov[0].decision_id
    assert governed.controlled.decision_id == gov[0].decision_id
    spans = trace.spans(name=SPAN_RESULT_GOVERNANCE)
    assert len(spans) == 1
    assert spans[0].status == "error"
    assert spans[0].decision_id == gov[0].decision_id
    assert spans[0].attributes["action"] == "fail"


def test_governance_failed_best_effort_when_audit_sink_down() -> None:
    """功能点：兜底路径决策审计写失败被吞掉，模型仍得到固定兜底错误信封。"""
    governor = ResultGovernor(
        decision_auditor=DecisionAuditor(FlakyDecisionSink(), low_risk_degrade=False)
    )
    broken = RawToolResult(
        tool_call_id="c1",
        tool_name="get_menu",
        is_error=True,
        error=None,
        risk="high",
        effect="write",
    )

    governed = governor.govern(broken)

    assert governed.controlled.is_error is True
    assert governed.controlled.error is not None
    assert governed.controlled.error.code == RESULT_GOVERNANCE_FAILED
    assert governed.record.decision_id == ""


# ---------------------------------------------------------------- P1-4 round_no 透传


def test_runtime_round_no_reaches_decision_execution_and_trace() -> None:
    """功能点：ExecutionContext.round_no 透传到闸门决策、执行审计与 trace span。"""
    decision_sink = RecordingDecisionSink()
    execution_sink = RecordingExecutionSink()
    trace = InMemoryTraceSink()
    auditor = DecisionAuditor(decision_sink, trace)
    exec_auditor = ExecutionAuditor(execution_sink, trace)
    handler = RecordingHandler()
    tool = _tool(handler=handler)
    runtime = ToolRuntime(
        {tool.name: True},
        set(),
        decision_auditor=auditor,
        execution_auditor=exec_auditor,
        trace=trace,
    )
    context = _context(trace_id="trace-r", round_no=3)

    result = asyncio.run(runtime.invoke(_snapshot(tool), _call(), context))

    assert result.is_error is False
    assert handler.calls == [{"store": "A"}]
    gate = [
        r
        for r in decision_sink.records
        if r.decision_point == "gate_check" and r.verdict == "allow"
    ]
    assert len(gate) == 1
    assert gate[0].reason_code == "ALLOWED"
    assert gate[0].round_no == 3
    assert gate[0].trace_id == "trace-r"
    assert gate[0].detail["approved"] is False
    assert gate[0].detail["confirmed"] is False

    assert [r.phase for r in execution_sink.records] == ["start", "end"]
    for record in execution_sink.records:
        assert record.round_no == 3
        assert record.decision_id == gate[0].decision_id

    spans = trace.spans(name=SPAN_EXECUTION_ATTEMPT, trace_id="trace-r")
    assert [s.attributes["phase"] for s in spans] == ["start", "end"]
    assert all(s.round_no == 3 for s in spans)
    assert all(s.decision_id == gate[0].decision_id for s in spans)


# ---------------------------------------------------------------- P1-5 审批/确认授权绑定


def test_runtime_store_credentials_bind_single_gate_allow_decision() -> None:
    """功能点：库内凭证消费成功不重复落 allow，只留一条 gate_check ALLOWED 汇总绑定。"""
    store = InMemoryApprovalStore()
    tool = _tool(policy=_policy(effect="commit", risk="high"))
    args = {"store": "A"}
    credential_ids: dict[str, str] = {}
    for channel in ("approval", "confirmation"):
        record = store.request(
            ApprovalRequest(
                trace_id="trace-a",
                user_id="u-1",
                tenant_id="t-1",
                tool_call_id="pre-approved",
                tool_name="get_menu",
                args=args,
                channel=channel,
            )
        )
        store.decide(record.id, approved=True, decided_by="tester")
        credential_ids[channel] = record.id

    decision_sink = RecordingDecisionSink()
    execution_sink = RecordingExecutionSink()
    trace = InMemoryTraceSink()
    auditor = DecisionAuditor(decision_sink, trace)
    exec_auditor = ExecutionAuditor(execution_sink, trace)
    handler = RecordingHandler()
    tool = _tool(handler=handler, policy=_policy(effect="commit", risk="high"))
    runtime = ToolRuntime(
        {tool.name: True},
        set(),
        approval_store=store,
        decision_auditor=auditor,
        execution_auditor=exec_auditor,
        trace=trace,
    )

    result = asyncio.run(
        runtime.invoke(
            _snapshot(tool),
            _call(arguments=args),
            _context(trace_id="trace-a", round_no=2),
            approval_decision_id="appr-dec",
            confirmation_decision_id="conf-dec",
        )
    )

    assert result.is_error is False
    assert handler.calls == [args]
    # 功能点：消费成功不再单独落 approval/confirmation allow（避免重复凭证）
    assert [
        r
        for r in decision_sink.records
        if r.decision_point in {"approval_decision", "confirmation_decision"}
    ] == []
    gate = [
        r
        for r in decision_sink.records
        if r.decision_point == "gate_check" and r.verdict == "allow"
    ]
    assert len(gate) == 1
    authorization = gate[0]
    assert authorization.reason_code == "ALLOWED"
    assert authorization.round_no == 2
    assert authorization.approval_ref == credential_ids["approval"]
    detail = authorization.detail
    assert detail["approved"] is True
    assert detail["confirmed"] is True
    assert detail["approval_decision_id"] == "appr-dec"
    assert detail["confirmation_decision_id"] == "conf-dec"
    assert detail["approval_ref"] == credential_ids["approval"]
    assert detail["confirmation_ref"] == credential_ids["confirmation"]
    # 功能点：执行审计绑定唯一的 gate 放行决策
    assert [r.phase for r in execution_sink.records] == ["start", "end"]
    assert all(
        r.decision_id == authorization.decision_id
        and r.round_no == 2
        for r in execution_sink.records
    )


def test_dispatcher_separates_approval_and_confirmation_decision_ids() -> None:
    """功能点：审批与确认放行各自落证并分别传 ID 给 runtime.invoke。"""
    runtime = RecordingRuntime()
    decision_sink = RecordingDecisionSink()
    auditor = DecisionAuditor(decision_sink)
    tool = _tool(policy=_policy(effect="commit", risk="high"))
    dispatcher = ToolDispatcher(
        runtime,
        approver=lambda call, tool_def: True,
        confirmer=lambda call, tool_def: True,
        decision_auditor=auditor,
    )

    results = asyncio.run(
        dispatcher.dispatch(
            [_call()],
            _snapshot(tool),
            _context(trace_id="trace-s"),
            EventEmitter(None),
            round_no=4,
        )
    )

    assert results[0].controlled.is_error is False
    assert len(runtime.preflights) == 1
    invocation = runtime.invocations[0]
    approval_id = invocation["approval_decision_id"]
    confirmation_id = invocation["confirmation_decision_id"]
    assert approval_id
    assert confirmation_id
    assert approval_id != confirmation_id
    by_point = {
        r.decision_point: r
        for r in decision_sink.records
        if r.decision_point in {"approval_decision", "confirmation_decision"}
    }
    assert by_point["approval_decision"].decision_id == approval_id
    assert by_point["approval_decision"].reason_code == "APPROVED"
    assert by_point["confirmation_decision"].decision_id == confirmation_id
    assert by_point["confirmation_decision"].reason_code == "CONFIRMED"
    assert all(r.round_no == 4 for r in by_point.values())


# ---------------------------------------------------------------- P1-8 预检时序


def test_dispatcher_preflight_blocks_before_approval_without_precheck() -> None:
    """功能点：需审批/确认的调用即使未声明 precheck，也先跑只读预检再交互。"""
    handler = RecordingHandler()
    tool = _tool(handler=handler, policy=_policy(effect="commit", risk="high"))
    decision_sink = RecordingDecisionSink()
    auditor = DecisionAuditor(decision_sink)
    runtime = ToolRuntime({tool.name: True}, set(), decision_auditor=auditor)
    approver_calls: list[str] = []
    dispatcher = ToolDispatcher(
        runtime,
        approver=lambda call, tool_def: approver_calls.append(call.id) or True,
        confirmer=lambda call, tool_def: True,
        decision_auditor=auditor,
    )

    results = asyncio.run(
        dispatcher.dispatch(
            [_call()],
            _snapshot(tool),
            _context(permissions=frozenset(), trace_id="trace-pf"),
            EventEmitter(None),
            round_no=1,
        )
    )

    assert results[0].controlled.is_error is True
    assert results[0].controlled.error is not None
    assert results[0].controlled.error.code == "PERMISSION_DENIED"
    # 预检已拦下：不触发审批/确认交互，也不执行 handler
    assert approver_calls == []
    assert handler.calls == []
    permission = [
        r for r in decision_sink.records if r.decision_point == "permission_check"
    ]
    assert len(permission) == 1
    assert permission[0].verdict == "block"


# ---------------------------------------------------------------- P1-7 trace 容量 / 执行审计


def test_in_memory_trace_sink_is_bounded() -> None:
    """功能点：内存 trace 容量上限，满后丢弃最旧 span，防止无界增长。"""
    sink = InMemoryTraceSink(max_spans=2)
    for index in range(3):
        sink.span("evt", trace_id="t", attributes={"index": index})

    spans = sink.spans()
    assert [s.attributes["index"] for s in spans] == [1, 2]
    assert sink.max_spans == 2
    with pytest.raises(ValueError):
        InMemoryTraceSink(max_spans=0)


def test_execution_auditor_emits_start_end_spans_and_flushes_spool() -> None:
    """功能点：执行审计 start/end 均打 span（phase 区分），失败入 spool 后可显式 flush。"""
    sink = FlakyExecutionSink()
    trace = InMemoryTraceSink()
    spool = AuditSpool()
    auditor = ExecutionAuditor(sink, trace, spool=spool)

    execution_id = auditor.start(
        decision_id="dec-1",
        trace_id="trace-e",
        round_no=2,
        tool_call_id="c1",
        tool_name="get_menu",
        risk="high",
        effect="write",
        args={"store": "A"},
    )
    spans = trace.spans(name=SPAN_EXECUTION_ATTEMPT)
    assert len(spans) == 1
    assert spans[0].attributes["phase"] == "start"
    assert spans[0].decision_id == "dec-1"
    assert spans[0].round_no == 2
    assert spans[0].execution_id == execution_id
    assert len(spool) == 1

    auditor.end(
        execution_id,
        status="success",
        duration_ms=5,
        raw_digest="digest",
        raw_size=10,
    )
    spans = trace.spans(name=SPAN_EXECUTION_ATTEMPT)
    assert [s.attributes["phase"] for s in spans] == ["start", "end"]
    assert spans[1].status == "ok"
    assert len(spool) == 2
    assert sink.records == []

    sink.fail = False
    assert auditor.flush() == 2
    assert len(spool) == 0
    assert [r.phase for r in sink.records] == ["start", "end"]
    assert all(r.execution_id == execution_id for r in sink.records)


# ---------------------------------------------------------------- P0-2 / P1-7 loop 异常终止与降级


def test_loop_llm_error_records_termination_decision_and_span() -> None:
    """功能点：LLM 异常上抛前补 termination 决策与 span（异常终止可追溯）。"""
    decision_sink = RecordingDecisionSink()
    trace = InMemoryTraceSink()
    auditor = DecisionAuditor(decision_sink, trace)
    llm = FakeLLM([LLMError("upstream down")])
    tool = _tool()
    agent = AgentLoop(
        llm,
        _snapshot(tool),
        ToolRuntime({tool.name: True}, set()),
        _context(),
        options=AgentLoopOptions(decision_auditor=auditor, trace_sink=trace),
    )

    with pytest.raises(LLMError):
        asyncio.run(agent.run("你好"))

    terms = [r for r in decision_sink.records if r.decision_point == "termination"]
    assert len(terms) == 1
    assert terms[0].verdict == "block"
    assert terms[0].reason_code == CODE_LLM_ERROR
    assert terms[0].round_no == 1
    spans = trace.spans(name=SPAN_TERMINATION)
    assert len(spans) == 1
    assert spans[0].status == "error"
    assert spans[0].attributes["reason_code"] == CODE_LLM_ERROR
    assert spans[0].attributes["stop_kind"] == "llm_error"


def test_loop_degrades_when_decision_audit_write_fails() -> None:
    """功能点：loop 层决策审计写失败默认降级，不破坏主流程完成。"""
    sink = FlakyDecisionSink()
    trace = InMemoryTraceSink()
    auditor = DecisionAuditor(sink, trace, low_risk_degrade=False)
    llm = FakeLLM([ChatResponse(content="好的")])
    tool = _tool()
    agent = AgentLoop(
        llm,
        _snapshot(tool),
        ToolRuntime({tool.name: True}, set()),
        _context(),
        options=AgentLoopOptions(decision_auditor=auditor, trace_sink=trace),
    )

    outcome = asyncio.run(agent.run("你好"))

    assert outcome.text == "好的"
    decision_spans = trace.spans(name=SPAN_DECISION)
    assert decision_spans
    assert any(
        s.status == "error" and s.attributes["audit_write_failed"] is True
        for s in decision_spans
    )


def test_loop_emit_decision_strict_raises_on_audit_error() -> None:
    """功能点：_emit_decision(strict=True) 保留 fail-closed 上抛语义。"""
    auditor = DecisionAuditor(FlakyDecisionSink(), low_risk_degrade=False)
    tool = _tool()
    agent = AgentLoop(
        FakeLLM([]),
        _snapshot(tool),
        ToolRuntime({tool.name: True}, set()),
        _context(),
        options=AgentLoopOptions(decision_auditor=auditor),
    )

    with pytest.raises(DecisionAuditError):
        agent._emit_decision(  # noqa: SLF001
            decision_point="termination",
            actor="loop",
            verdict="block",
            reason_code="TEST_STRICT",
            strict=True,
        )


# ---------------------------------------------------------------- P1-6 / P1-7 CLI 接线


def test_export_trace_dump_and_decision_spool_path(tmp_path: Path) -> None:
    """功能点：导出内存 span 为 JSON；决策 spool 路径由执行 spool 派生。"""
    trace = InMemoryTraceSink()
    trace.span(
        SPAN_DECISION,
        trace_id="t-1",
        decision_id="d-1",
        attributes={"a": 1},
    )
    path = tmp_path / "nested" / "trace.json"

    export_trace_dump(trace, path)

    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["span_count"] == 1
    assert data["spans"][0]["name"] == SPAN_DECISION
    assert data["spans"][0]["decision_id"] == "d-1"
    assert data["spans"][0]["attributes"] == {"a": 1}

    # 非内存 trace 落点不导出也不报错
    skipped = tmp_path / "skipped.json"
    export_trace_dump(NoopTraceSink(), skipped, on_notice=lambda _m: None)
    assert not skipped.exists()

    assert derive_decision_spool_path(
        Path("var/audit.spool.jsonl")
    ) == Path("var/audit.spool.decision.jsonl")
    assert derive_decision_spool_path(None) is None


def test_build_governance_wires_shared_trace_and_spools(tmp_path: Path) -> None:
    """功能点：build_governance 返回 GovernanceStack，双审计共享 trace 且各自挂补偿 spool。"""
    settings = Settings(trace_enabled=True, audit_low_risk_degrade=True)
    stack = build_governance(
        settings,
        InMemoryAuditStore(),
        spool_path=tmp_path / "audit.spool.jsonl",
    )

    assert isinstance(stack, GovernanceStack)
    assert isinstance(stack.trace_sink, InMemoryTraceSink)
    assert stack.governor._decision_auditor is stack.decision_auditor  # noqa: SLF001
    assert stack.decision_auditor._trace is stack.trace_sink  # noqa: SLF001
    assert stack.execution_auditor._trace is stack.trace_sink  # noqa: SLF001
    assert stack.decision_auditor._spool is not None  # noqa: SLF001
    assert stack.execution_auditor._spool is not None  # noqa: SLF001

    # 生命周期收尾收拢到 GovernanceStack：flush 双审计、导出共享 trace
    assert stack.flush() == (0, 0)
    dump_path = tmp_path / "trace.json"
    stack.dump_trace(dump_path, on_notice=lambda _m: None)
    assert json.loads(dump_path.read_text(encoding="utf-8"))["span_count"] == 0
