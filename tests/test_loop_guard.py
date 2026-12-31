"""严格完成契约与护栏钩子的验收测试（mock LLM，不联网）。

覆盖本轮改造的核心约定：
1. 严格模式：自然停不算完成（status="completed" / code="NATURAL_STOP" /
   completed=False / artifact=None）；
2. terminal 工具（finish_task）整批成功执行才算显式完成：completed=True、
   code="TASK_COMPLETED"、artifact 原样透传、立即终止不再调模型；
3. 混批 / 入参非法 / 无权限 / 执行失败 / 非法回执都不构成完成声明，继续下一轮；
4. 多条 terminal 成功时取最后一条声明；
5. LoopGuard + MaxRoundsGuard：耗尽轮次叫停（stopped / MAX_TURNS_EXCEEDED），
   第 N 轮恰好自然收束不误报，回调收到完整 TurnReport；
6. 自定义 GuardPolicy 可显式裁决 completed=True；
7. guard 抛异常 fail-closed：finish_turn 异常 -> failed / GUARD_ERROR 且不再调模型；
   finalize 异常 -> failed / GUARD_ERROR 且保留内核给出的 text（用户要求保留 text 字段）；
8. terminal / 自然停 / 中止轮不进入 finish_turn 钩子；
9. RunOutcome 不变量与 finalize_outcome 防御分支；
10. detect_termination 单元测试（完成声明的判定细节）。
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from typing import Any

import pytest

from order_agent.agent import (
    AgentEnd,
    AgentEvent,
    AgentHooks,
    AgentLoop,
    AgentLoopOptions,
    AgentStart,
    GuardVerdict,
    LoopGuard,
    LoopResult,
    MaxRoundsGuard,
    RunOutcome,
    ToolTermination,
    TurnEnd,
    TurnReport,
    TurnStart,
    detect_termination,
    finalize_outcome,
)
from order_agent.llm.contracts import (
    ChatResponse,
    ChatStreamEnd,
    Message,
    StreamEvent,
    ToolCallRequest,
)
from order_agent.runtime.contracts import (
    ExecutionContext,
    ToolCall,
    ToolError,
)
from order_agent.runtime.executor import ToolRuntime
from order_agent.runtime.registry import ToolRegistry, ToolSnapshot
from order_agent.runtime.results import RawToolResult, invalid_arguments_result
from order_agent.tools import FINISH_TASK_TOOL_NAME, build_local_tools

# ---------------------------------------------------------------- 假 LLM


class StreamLLM:
    """按脚本产出流式事件（或抛异常）的假客户端。"""

    def __init__(self, script: list[list[StreamEvent] | Exception]) -> None:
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


# ------------------------------------------------------------ 脚本构造


def _text(content: str) -> list[StreamEvent]:
    """纯文本回复的流式脚本。"""
    return [ChatStreamEnd(ChatResponse(content=content))]


def _truncated(content: str) -> list[StreamEvent]:
    """被 max_tokens 截断的回复脚本（stop_reason="length"）。"""
    return [ChatStreamEnd(ChatResponse(content=content, stop_reason="length"))]


def _aborted_text(content: str) -> list[StreamEvent]:
    """响应自带 stop_reason="aborted" 且带部分文本的脚本。"""
    return [ChatStreamEnd(ChatResponse(content=content, stop_reason="aborted"))]


def _tool_batch(
    calls: Sequence[tuple[str, str, dict[str, Any]]],
    *,
    content: str | None = None,
) -> list[StreamEvent]:
    """构造一批工具调用的流式脚本（(call_id, name, arguments) 三元组）。"""
    requests = tuple(
        ToolCallRequest(
            id=call_id,
            name=name,
            arguments=json.dumps(arguments, ensure_ascii=False),
        )
        for call_id, name, arguments in calls
    )
    return [ChatStreamEnd(ChatResponse(content=content, tool_calls=requests))]


# ------------------------------------------------------------ 装配辅助


def _local_runtime() -> ToolRuntime:
    """装配只挂本地工具的运行时。"""
    tools = build_local_tools()
    enabled = {tool.name: True for tool in tools}
    return ToolRuntime(enabled, healthy_dependencies={"local-profile-store"})


def _local_snapshot() -> ToolSnapshot:
    """构造只挂本地工具的快照。"""
    tools = build_local_tools()
    registry = ToolRegistry()
    for tool in tools:
        registry.register(tool)
    routes = {tool.name: tool.version for tool in tools}
    return registry.snapshot(routes, {name: True for name in routes})


def _context(
    *,
    permissions: frozenset[str] = frozenset({"profile:read", "task:finish"}),
) -> ExecutionContext:
    """构造测试用执行上下文（默认带 finish_task 所需权限）。"""
    return ExecutionContext(
        user_id="cust-1001",
        tenant_id="demo-tenant",
        permissions=permissions,
    )


def _agent(llm: Any, **kwargs: Any) -> AgentLoop:
    """装配一个挂本地工具的 AgentLoop。"""
    return AgentLoop(
        llm,
        _local_snapshot(),
        _local_runtime(),
        _context(),
        options=AgentLoopOptions(**kwargs),
    )


def _run(agent: AgentLoop, prompt: str = "帮我处理") -> RunOutcome:
    """同步跑一轮并返回 RunOutcome。"""
    return asyncio.run(agent.run(prompt))


# ------------------------------------------------------------ 护栏替身


class _Recorder:
    """on_event 订阅器：原样记录事件流，供生命周期闭合断言使用。"""

    def __init__(self) -> None:
        self.events: list[AgentEvent] = []

    def __call__(self, event: AgentEvent) -> None:
        self.events.append(event)


class RecordingPolicy:
    """记录每次回调收到的 TurnReport，并委托可选的裁决函数。"""

    def __init__(
        self,
        verdict_fn: Callable[[TurnReport], GuardVerdict | None] | None = None,
    ) -> None:
        self.reports: list[TurnReport] = []
        self._verdict_fn = verdict_fn

    def after_turn(self, report: TurnReport) -> GuardVerdict | None:
        """记录快照；未提供裁决函数时放行（返回 None）。"""
        self.reports.append(report)
        if self._verdict_fn is not None:
            return self._verdict_fn(report)
        return None


class ExplodingPolicy:
    """回调必抛异常：验证 LoopGuard 不吞异常、loop 按 fail-closed 收束。"""

    def __init__(self, message: str = "护栏崩了") -> None:
        self.calls = 0
        self._message = message

    def after_turn(self, report: TurnReport) -> GuardVerdict | None:
        """记录调用后抛异常。"""
        self.calls += 1
        raise RuntimeError(self._message)


# ------------------------------------------------------------ 严格模式：自然停


def test_natural_stop_is_not_completion() -> None:
    """自然停（模型不再调工具）只算对话收束：completed=False、无 artifact。"""
    llm = StreamLLM([_text("您好，想喝点什么？")])
    policy = RecordingPolicy()
    guard = LoopGuard([policy])
    agent = _agent(
        llm,
        hooks=AgentHooks(finish_turn=guard.after_turn, finalize=guard.finalize),
    )

    result = _run(agent, "你好")

    assert result.status == "completed"
    assert result.code == "NATURAL_STOP"
    assert result.completed is False
    assert result.artifact is None
    assert result.text == "您好，想喝点什么？"
    assert result.message == "模型已结束回复，但未显式声明任务完成"
    assert result.abort_reason is None
    # 自然停不进入 finish_turn 护栏钩子
    assert policy.reports == []


# ------------------------------------------------------------ terminal 完成声明


def test_finish_task_marks_completed_and_stops_immediately() -> None:
    """finish_task 成功执行：显式完成、artifact 透传、立即终止不再调模型。"""
    llm = StreamLLM(
        [
            _tool_batch(
                [
                    (
                        "call-finish",
                        FINISH_TASK_TOOL_NAME,
                        {
                            "message": "已为您下单",
                            "artifact": {"order_id": "o-1"},
                        },
                    )
                ]
            )
        ]
    )
    policy = RecordingPolicy()
    # 即使 max_rounds=1，terminal 终止轮也不进入护栏，不会被误判超限
    guard = LoopGuard([policy, MaxRoundsGuard(1)])
    agent = _agent(
        llm,
        hooks=AgentHooks(finish_turn=guard.after_turn, finalize=guard.finalize),
    )

    result = _run(agent, "帮我下单")

    assert result.status == "completed"
    assert result.code == "TASK_COMPLETED"
    assert result.completed is True
    assert result.artifact == {"order_id": "o-1"}
    assert result.message == "已为您下单"
    # assistant 没有正文时，text 取完成声明里的 message
    assert result.text == "已为您下单"
    # 终止后不再进入下一轮模型调用
    assert len(llm.requests) == 1
    assert policy.reports == []


def test_finish_task_prefers_assistant_text_for_outcome_text() -> None:
    """同一轮 assistant 有正文时，text 优先取正文而不是完成声明。"""
    llm = StreamLLM(
        [
            _tool_batch(
                [
                    (
                        "call-finish",
                        FINISH_TASK_TOOL_NAME,
                        {"message": "下单完成", "artifact": {"order_id": "o-2"}},
                    )
                ],
                content="好的，这就为您办。",
            )
        ]
    )
    agent = _agent(llm)

    result = _run(agent, "帮我下单")

    assert result.completed is True
    assert result.code == "TASK_COMPLETED"
    assert result.message == "下单完成"
    assert result.artifact == {"order_id": "o-2"}
    assert result.text == "好的，这就为您办。"
    assert len(llm.requests) == 1


def test_mixed_batch_with_non_terminal_tool_does_not_terminate() -> None:
    """混批（terminal + 非 terminal）不构成完成声明，继续下一轮。"""
    llm = StreamLLM(
        [
            _tool_batch(
                [
                    ("call-loc", "local_get_user_location", {}),
                    ("call-finish", FINISH_TASK_TOOL_NAME, {"message": "完成"}),
                ]
            ),
            _text("都办好了。"),
        ]
    )
    agent = _agent(llm)

    result = _run(agent, "查位置并完成")

    assert result.status == "completed"
    assert result.code == "NATURAL_STOP"
    assert result.completed is False
    assert result.artifact is None
    assert result.text == "都办好了。"
    # 混批不终止：进入第 2 轮模型调用，且两条工具回执都回填
    assert len(llm.requests) == 2
    tool_messages = [
        m for m in llm.requests[1]["messages"] if m.get("role") == "tool"
    ]
    assert [m["tool_call_id"] for m in tool_messages] == [
        "call-loc",
        "call-finish",
    ]


def test_invalid_finish_task_arguments_do_not_terminate() -> None:
    """finish_task 入参非法被闸门拒绝：回执 is_error，不构成完成声明。"""
    llm = StreamLLM(
        [
            # 多余字段触发 StrictModel 校验失败 -> INVALID_ARGUMENT 回执
            _tool_batch([("call-bad", FINISH_TASK_TOOL_NAME, {"unexpected": 1})]),
            _text("参数不对，我重来。"),
        ]
    )
    agent = _agent(llm)

    result = _run(agent, "完成任务")

    assert result.code == "NATURAL_STOP"
    assert result.completed is False
    assert len(llm.requests) == 2
    receipts = [
        m for m in llm.requests[1]["messages"] if m.get("role") == "tool"
    ]
    payload = json.loads(receipts[0]["content"])
    assert payload["status"] == "error"
    assert payload["error"]["code"] == "INVALID_ARGUMENT"


def test_finish_task_without_permission_does_not_terminate() -> None:
    """缺少 task:finish 权限时被闸门拒绝：不构成完成声明，继续下一轮。"""
    llm = StreamLLM(
        [
            _tool_batch(
                [("call-finish", FINISH_TASK_TOOL_NAME, {"message": "完成"})]
            ),
            _text("我没有权限完成这个任务。"),
        ]
    )
    agent = AgentLoop(
        llm,
        _local_snapshot(),
        _local_runtime(),
        _context(permissions=frozenset({"profile:read"})),
    )

    result = _run(agent, "完成任务")

    assert result.code == "NATURAL_STOP"
    assert result.completed is False
    assert len(llm.requests) == 2
    receipts = [
        m for m in llm.requests[1]["messages"] if m.get("role") == "tool"
    ]
    payload = json.loads(receipts[0]["content"])
    assert payload["status"] == "error"
    assert payload["error"]["code"] == "PERMISSION_DENIED"


def test_multiple_terminal_calls_take_the_last_declaration() -> None:
    """同一批多条 terminal 成功时，取最后一条声明作为最终结果。"""
    llm = StreamLLM(
        [
            _tool_batch(
                [
                    (
                        "call-1",
                        FINISH_TASK_TOOL_NAME,
                        {"message": "第一次声明", "artifact": {"step": 1}},
                    ),
                    (
                        "call-2",
                        FINISH_TASK_TOOL_NAME,
                        {"message": "第二次声明", "artifact": {"step": 2}},
                    ),
                ]
            )
        ]
    )
    agent = _agent(llm)

    result = _run(agent, "完成任务")

    assert result.completed is True
    assert result.code == "TASK_COMPLETED"
    assert result.message == "第二次声明"
    assert result.artifact == {"step": 2}
    assert result.text == "第二次声明"
    assert len(llm.requests) == 1


# ------------------------------------------------------------ 护栏策略


def test_loop_guard_stops_when_round_budget_is_exhausted() -> None:
    """耗尽轮次上限：护栏叫停（stopped / MAX_TURNS_EXCEEDED）并携带完整报告。"""
    llm = StreamLLM(
        [
            _tool_batch([("call-1", "local_get_user_location", {})]),
            _tool_batch([("call-2", "local_get_user_location", {})]),
            _text("这一轮不该被调用"),
        ]
    )
    policy = RecordingPolicy()
    guard = LoopGuard([policy, MaxRoundsGuard(2)])
    agent = _agent(
        llm,
        hooks=AgentHooks(finish_turn=guard.after_turn, finalize=guard.finalize),
    )

    result = _run(agent, "一直查")

    assert result.status == "stopped"
    assert result.code == "MAX_TURNS_EXCEEDED"
    assert result.completed is False
    assert result.artifact is None
    assert result.text == ""
    assert result.message == "任务未完成，已达到 2 轮上限"
    # 护栏叫停后不再发起第 3 次模型调用
    assert len(llm.requests) == 2
    # 每次回调都携带该轮的完整事实
    assert [report.round_no for report in policy.reports] == [1, 2]
    assert all(report.will_continue for report in policy.reports)
    assert all(len(report.tool_results) == 1 for report in policy.reports)
    assert all(
        report.assistant_message is not None
        and report.assistant_message["role"] == "assistant"
        for report in policy.reports
    )


def test_max_rounds_does_not_misreport_a_natural_stop_on_the_last_round() -> None:
    """第 N 轮恰好自然收束时不触发超限：自然停不走护栏钩子。"""
    llm = StreamLLM(
        [
            _tool_batch([("call-1", "local_get_user_location", {})]),
            _text("已完成查询。"),
        ]
    )
    guard = LoopGuard([MaxRoundsGuard(2)])
    agent = _agent(
        llm,
        hooks=AgentHooks(finish_turn=guard.after_turn, finalize=guard.finalize),
    )

    result = _run(agent, "查一下")

    assert result.status == "completed"
    assert result.code == "NATURAL_STOP"
    assert result.completed is False
    assert result.message != "任务未完成，已达到 2 轮上限"
    assert len(llm.requests) == 2


def test_custom_policy_can_explicitly_declare_completion() -> None:
    """护栏显式裁决 completed=True：即使没有 terminal 工具也算完成。"""
    llm = StreamLLM(
        [_tool_batch([("call-1", "local_get_user_location", {})])]
    )
    completer = RecordingPolicy(
        verdict_fn=lambda report: GuardVerdict(
            action="end",
            code="POLICY_COMPLETED",
            message="策略判定任务已完成",
            completed=True,
            artifact={"summary": "ok"},
        )
    )
    guard = LoopGuard([completer])
    agent = _agent(
        llm,
        hooks=AgentHooks(finish_turn=guard.after_turn, finalize=guard.finalize),
    )

    result = _run(agent, "做完它")

    assert result.status == "completed"
    assert result.code == "POLICY_COMPLETED"
    assert result.completed is True
    assert result.artifact == {"summary": "ok"}
    assert result.message == "策略判定任务已完成"
    assert result.text == ""
    assert len(llm.requests) == 1


def test_aborted_turn_does_not_call_finish_turn() -> None:
    """中止轮不进入 finish_turn 护栏钩子，部分文本保留。"""
    llm = StreamLLM([_aborted_text("说到一半")])
    policy = RecordingPolicy()
    guard = LoopGuard([policy])
    agent = _agent(
        llm,
        hooks=AgentHooks(finish_turn=guard.after_turn, finalize=guard.finalize),
    )

    result = _run(agent, "你好")

    assert result.status == "aborted"
    assert result.code == "ABORTED"
    assert result.abort_reason == "user"
    assert result.text == "说到一半"
    assert policy.reports == []


# ------------------------------------------------------------ guard 异常 fail-closed


def test_finish_turn_exception_fails_closed() -> None:
    """finish_turn 抛异常：fail-closed（failed / GUARD_ERROR），不再进入下一轮。"""
    llm = StreamLLM(
        [
            _tool_batch([("call-1", "local_get_user_location", {})]),
            _text("这一轮不该被调用"),
        ]
    )
    exploding = ExplodingPolicy("护栏崩了")
    guard = LoopGuard([exploding])
    agent = _agent(
        llm,
        hooks=AgentHooks(finish_turn=guard.after_turn, finalize=guard.finalize),
    )
    recorder = _Recorder()

    result = asyncio.run(agent.run("查一下", on_event=recorder))

    assert result.status == "failed"
    assert result.code == "GUARD_ERROR"
    assert result.completed is False
    assert result.artifact is None
    # 工具轮没有最终文本，text 保留为空串（字段仍在）
    assert result.text == ""
    assert result.message == "护栏崩了"
    # fail-closed：只调了一次模型，不进入下一轮
    assert len(llm.requests) == 1
    assert exploding.calls == 1
    # 事件闭合：agent 与 turn 成对，AgentEnd.outcome 与返回值为同一对象
    events = recorder.events
    assert sum(isinstance(e, AgentStart) for e in events) == 1
    agent_ends = [e for e in events if isinstance(e, AgentEnd)]
    assert len(agent_ends) == 1
    assert agent_ends[0].outcome is result
    assert sum(isinstance(e, TurnStart) for e in events) == 1
    assert sum(isinstance(e, TurnEnd) for e in events) == 1


def test_finalize_exception_fails_closed_and_keeps_text() -> None:
    """finalize 抛异常：fail-closed 且保留内核给出的文本（RunOutcome.text 不丢）。"""

    def exploding_finalize(result: LoopResult) -> RunOutcome:
        raise RuntimeError("映射崩了")

    llm = StreamLLM([_text("模型回复正文")])
    agent = _agent(llm, hooks=AgentHooks(finalize=exploding_finalize))
    recorder = _Recorder()

    result = asyncio.run(agent.run("你好", on_event=recorder))

    assert result.status == "failed"
    assert result.code == "GUARD_ERROR"
    assert result.completed is False
    assert result.artifact is None
    assert result.message == "映射崩了"
    # 关键约定：护栏故障不吞掉已产出的文本
    assert result.text == "模型回复正文"
    agent_ends = [e for e in recorder.events if isinstance(e, AgentEnd)]
    assert len(agent_ends) == 1
    assert agent_ends[0].outcome is result


def test_finalize_exception_keeps_partial_text_on_truncation() -> None:
    """截断回执上 finalize 抛异常：同样保留部分文本。"""

    def exploding_finalize(result: LoopResult) -> RunOutcome:
        raise ValueError("二次映射失败")

    llm = StreamLLM([_truncated("说到一半")])
    agent = _agent(llm, hooks=AgentHooks(finalize=exploding_finalize))

    result = _run(agent, "讲个长故事")

    assert result.status == "failed"
    assert result.code == "GUARD_ERROR"
    assert result.message == "二次映射失败"
    assert result.text == "说到一半"


# ------------------------------------------------------------ 契约与判定细节


def test_run_outcome_invariants() -> None:
    """RunOutcome 不变量：非 completed 状态不得 completed=True；无完成不得带 artifact。"""
    # 合法：显式完成携带 artifact
    ok = RunOutcome(status="completed", completed=True, artifact={"a": 1})
    assert ok.completed is True
    assert ok.artifact == {"a": 1}

    # 默认值即严格模式的自然停语义
    default = RunOutcome()
    assert default.status == "completed"
    assert default.code == "NATURAL_STOP"
    assert default.completed is False
    assert default.artifact is None

    for status in ("stopped", "aborted", "failed"):
        with pytest.raises(ValueError, match="completed=True"):
            RunOutcome(status=status, completed=True)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="artifact"):
        RunOutcome(completed=False, artifact={"a": 1})


def test_finalize_outcome_defensive_branches() -> None:
    """缺失完成声明 / 裁决的防御分支 fail-closed，且保留文本。"""
    missing_termination = finalize_outcome(
        LoopResult(stop_kind="tool_terminate", text="abc")
    )
    assert missing_termination.status == "failed"
    assert missing_termination.code == "GUARD_ERROR"
    assert missing_termination.text == "abc"

    missing_verdict = finalize_outcome(
        LoopResult(stop_kind="policy_stop", text="abc")
    )
    assert missing_verdict.status == "stopped"
    assert missing_verdict.code == "STOP_REQUESTED"
    assert missing_verdict.text == "abc"


def test_finalize_outcome_defaults_completed_code_when_verdict_code_blank() -> None:
    """护栏裁决 completed=True 但 code 为空串时回退 TASK_COMPLETED。"""
    outcome = finalize_outcome(
        LoopResult(
            stop_kind="policy_stop",
            verdict=GuardVerdict(
                action="end",
                code="",
                message="完成",
                completed=True,
            ),
        )
    )

    assert outcome.status == "completed"
    assert outcome.code == "TASK_COMPLETED"
    assert outcome.completed is True


def test_finalize_outcome_rejects_unknown_stop_kind() -> None:
    """未知 stop_kind：finalize 抛 ValueError，不静默归类。"""
    with pytest.raises(ValueError, match="未知 stop_kind"):
        finalize_outcome(LoopResult(stop_kind="weird"))  # type: ignore[arg-type]


# ------------------------------------------------------------ detect_termination


def _finish_call(
    call_id: str = "call-1",
    message: str = "完成",
    artifact: dict[str, Any] | None = None,
) -> ToolCall:
    """构造一个 finish_task 调用（arguments 为 dict 形态）。"""
    arguments: dict[str, Any] = {"message": message}
    if artifact is not None:
        arguments["artifact"] = artifact
    return ToolCall(id=call_id, name=FINISH_TASK_TOOL_NAME, arguments=arguments)


def _result(
    call_id: str = "call-1",
    content: str | None = None,
    *,
    tool_name: str = FINISH_TASK_TOOL_NAME,
    is_error: bool = False,
) -> RawToolResult:
    """构造一个原始工具结果（功能点：detect_termination 控制面只读 RawToolResult）。

    默认是成功的 finish_task 出参；content 为 JSON 对象且带 message 时按
    executor 口径填充 terminal_message / terminal_artifact，非 JSON 或非对象
    形状没有结构化完成声明（terminal_message=None）。
    """
    if is_error:
        return RawToolResult(
            tool_call_id=call_id,
            tool_name=tool_name,
            is_error=True,
            error=ToolError(code="TOOL_FAILED", message="工具执行失败"),
        )
    if content is None:
        payload: Any = {
            "ok": True,
            "completed": True,
            "message": "完成",
            "artifact": None,
        }
    else:
        try:
            payload = json.loads(content)
        except (TypeError, ValueError):
            payload = content
    terminal_message: str | None = None
    terminal_artifact: dict[str, Any] | None = None
    if isinstance(payload, dict) and tool_name == FINISH_TASK_TOOL_NAME:
        message = payload.get("message")
        if isinstance(message, str):
            terminal_message = message
        artifact = payload.get("artifact")
        if isinstance(artifact, dict):
            terminal_artifact = artifact
    return RawToolResult(
        tool_call_id=call_id,
        tool_name=tool_name,
        is_error=False,
        payload=payload,
        terminal_message=terminal_message,
        terminal_artifact=terminal_artifact,
    )


FINISH_CALL = _finish_call("call-1", "已下单", {"order_id": "o-1"})
FINISH_OK = _result(
    "call-1",
    json.dumps(
        {
            "ok": True,
            "completed": True,
            "message": "已下单",
            "artifact": {"order_id": "o-1"},
        },
        ensure_ascii=False,
    ),
)
LOCATION_CALL = ToolCall(
    id="call-1", name="local_get_user_location", arguments={}
)
# 功能点：非法参数回执为 RawToolResult（INVALID_ARGUMENT / retry_scope=new_args）
INVALID_RECEIPT = invalid_arguments_result(
    "call-bad", FINISH_TASK_TOOL_NAME, "工具参数不是合法 JSON 对象"
)


def test_detect_termination_accepts_successful_terminal_batch() -> None:
    """整批成功执行的 terminal 工具 -> 产出完成声明。"""
    termination = detect_termination(
        _local_snapshot(), [FINISH_CALL], [FINISH_OK]
    )

    assert termination == ToolTermination(
        tool_call_id="call-1",
        tool_name="finish_task",
        message="已下单",
        artifact={"order_id": "o-1"},
    )


@pytest.mark.parametrize(
    ("calls", "results", "invalid"),
    [
        pytest.param([], [], (), id="空批次"),
        pytest.param(
            [FINISH_CALL], [FINISH_OK], (INVALID_RECEIPT,), id="含非法参数回执"
        ),
        pytest.param([FINISH_CALL], [], (), id="结果数量不一致"),
        pytest.param(
            [LOCATION_CALL],
            [_result("call-1", '{"city": "北京"}', tool_name="local_get_user_location")],
            (),
            id="非-terminal-工具",
        ),
        pytest.param(
            [FINISH_CALL], [_result("call-1", is_error=True)], (), id="工具执行失败"
        ),
        pytest.param(
            [FINISH_CALL], [_result("call-1", "不是 JSON")], (), id="回执不是-JSON"
        ),
        pytest.param(
            [FINISH_CALL], [_result("call-1", "[1, 2]")], (), id="回执不是-JSON-对象"
        ),
        pytest.param(
            [LOCATION_CALL, FINISH_CALL],
            [_result("call-1", '{"city": "北京"}', tool_name="local_get_user_location"), FINISH_OK],
            (),
            id="混入非-terminal-工具",
        ),
    ],
)
def test_detect_termination_rejects_non_terminating_batches(
    calls: list[ToolCall],
    results: list[RawToolResult],
    invalid: tuple[RawToolResult, ...],
) -> None:
    """任何一条不满足条件都不构成完成声明，返回 None 继续默认调度。"""
    assert (
        detect_termination(
            _local_snapshot(), calls, results, invalid=invalid
        )
        is None
    )


def test_detect_termination_takes_last_terminal_declaration() -> None:
    """多条 terminal 成功时取最后一条声明。"""
    calls = [
        _finish_call("c1", "第一次", {"step": 1}),
        _finish_call("c2", "第二次", {"step": 2}),
    ]
    results = [
        _result(
            "c1",
            json.dumps(
                {"message": "第一次", "artifact": {"step": 1}},
                ensure_ascii=False,
            ),
        ),
        _result(
            "c2",
            json.dumps(
                {"message": "第二次", "artifact": {"step": 2}},
                ensure_ascii=False,
            ),
        ),
    ]

    termination = detect_termination(_local_snapshot(), calls, results)

    assert termination is not None
    assert termination.tool_call_id == "c2"
    assert termination.message == "第二次"
    assert termination.artifact == {"step": 2}


def test_detect_termination_ignores_non_object_artifact() -> None:
    """artifact 不是 JSON 对象时视为无交付物，但完成声明仍成立。"""
    content = json.dumps(
        {"message": "完成", "artifact": ["a", "b"]}, ensure_ascii=False
    )
    termination = detect_termination(
        _local_snapshot(),
        [_finish_call()],
        [_result("call-1", content)],
    )

    assert termination is not None
    assert termination.message == "完成"
    assert termination.artifact is None
