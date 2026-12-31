"""计划工具与执行装配测试：工具契约/策略、七 handler 行为、工具链挂载、完成闸门、进度卡。"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any

import pytest
from pydantic import ValidationError

from order_agent.abort import AbortController
from order_agent.llm.contracts import ChatResponse, Message, StreamEvent
from order_agent.llm.errors import LLMError, LLMErrorKind, LLMQuotaExceeded
from order_agent.planning import (
    CANCEL_PLAN_TOOL,
    CREATE_PLAN_TOOL,
    GET_PLAN_TOOL,
    LIST_PLANS_TOOL,
    PATCH_PLAN_TOOL,
    PLAN_ALREADY_ACTIVE,
    PLAN_DECOMPOSE_FAILED,
    PLAN_DECOMPOSE_INVALID,
    PLAN_LLM_UNAVAILABLE,
    PLAN_MAX_STEPS,
    PLAN_OBSERVATION_MAX_CHARS,
    PLAN_READ_PERMISSION,
    PLAN_STORE_DEPENDENCY,
    PLAN_WRITE_PERMISSION,
    REPLAN_TOOL,
    UPDATE_PLAN_STEP_TOOL,
    InMemoryPlanStore,
    PlanStore,
    StepSpec,
    build_plan_tools,
    completed_count,
    make_finish_task_plan_gate,
    make_plan_context_transform,
    make_plan_probe,
    plan_summary,
    ready_step_ids,
    render_card,
    render_snapshot,
    render_summary,
)
from order_agent.planning.prompts import DECOMPOSE_SYSTEM_PROMPT
from order_agent.planning.tools import PLAN_LLM_TIMEOUT_S
from order_agent.runtime.contracts import ExecutionContext, ToolBusinessError, ToolCall
from order_agent.toolchain import ToolchainOptions, build_toolchain
from order_agent.tools.terminal import FINISH_TASK_TOOL_NAME

PLAN_TOOL_NAMES = (
    CREATE_PLAN_TOOL,
    GET_PLAN_TOOL,
    LIST_PLANS_TOOL,
    UPDATE_PLAN_STEP_TOOL,
    PATCH_PLAN_TOOL,
    REPLAN_TOOL,
    CANCEL_PLAN_TOOL,
)


# ---------------------------------------------------------------- 假拆解 LLM


class FakeDecomposeLLM:
    """实现 LLMProvider.complete 的假拆解模型（记录请求、按预设返回响应或抛异常）。"""

    def __init__(self, responses: Sequence[ChatResponse | Exception]) -> None:
        self._responses = list(responses)
        self.model = "fake-decompose"
        self.requests: list[dict[str, Any]] = []

    async def complete(
        self,
        messages: Sequence[Message],
        **kwargs: Any,
    ) -> ChatResponse:
        """记录请求并返回预设响应；预设是异常则抛出。"""
        self.requests.append({"messages": list(messages), **kwargs})
        result = self._responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    async def astream(
        self,
        messages: Sequence[Message],
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        """拆解走 complete，不会调用流式接口。"""
        raise NotImplementedError
        yield  # pragma: no cover

    async def aclose(self) -> None:
        """释放资源（空操作）。"""
        return None


# ---------------------------------------------------------------- 测试辅助


def _spec(step_id: str, *, depends_on: tuple[str, ...] = ()) -> StepSpec:
    """构造测试用步骤规格。"""
    return StepSpec(
        id=step_id,
        objective=f"完成 {step_id}",
        depends_on=list(depends_on),
    )


def _simple_step(step_id: str = "step-1", **overrides: Any) -> dict[str, Any]:
    """构造拆解 JSON 里的一步。"""
    data: dict[str, Any] = {
        "id": step_id,
        "objective": f"完成 {step_id}",
        "depends_on": [],
        "success_criteria": ["验收"],
    }
    data.update(overrides)
    return data


def _steps_json(steps: Sequence[Mapping[str, Any]]) -> str:
    """把步骤列表包装成拆解模型约定的 JSON 文本。"""
    return json.dumps({"steps": list(steps)}, ensure_ascii=False)


def _ctx(trace_id: str = "trace-1", *, signal: Any = None) -> ExecutionContext:
    """构造计划工具执行上下文（已授予计划读写权限）。"""
    return ExecutionContext(
        user_id="cust-1001",
        tenant_id="tenant_a",
        permissions=frozenset({PLAN_READ_PERMISSION, PLAN_WRITE_PERMISSION}),
        trace_id=trace_id,
        signal=signal,
    )


def _tools(store: PlanStore, llm: Any = None) -> dict[str, Any]:
    """按名称构造七个计划工具（含绑定好的 handler）。"""
    return {tool.name: tool for tool in build_plan_tools(store, llm=llm)}


def _run(handler: Any, params: Mapping[str, Any], context: ExecutionContext) -> Any:
    """同步执行异步 handler。"""
    return asyncio.run(handler(dict(params), context))


def _expect_error(
    code: str,
    handler: Any,
    params: Mapping[str, Any],
    context: ExecutionContext,
) -> ToolBusinessError:
    """断言 handler 抛出指定 code 的业务错误。"""
    with pytest.raises(ToolBusinessError) as excinfo:
        asyncio.run(handler(dict(params), context))
    assert excinfo.value.code == code
    return excinfo.value


# ---------------------------------------------------------------- 工具定义与策略


def test_build_plan_tools_declares_seven_tools_with_policies() -> None:
    """七个计划工具的契约、权限、副作用与重试策略。"""
    store = InMemoryPlanStore()
    tools = build_plan_tools(store, llm=None)
    by_name = {tool.name: tool for tool in tools}

    assert tuple(by_name) == PLAN_TOOL_NAMES

    for name in PLAN_TOOL_NAMES:
        tool = by_name[name]
        assert tool.source == "local"
        assert tool.terminal is False
        assert tool.policy.dependencies == (PLAN_STORE_DEPENDENCY,)
        assert tool.policy.risk == "low"
        assert tool.input_model is not None
        assert tool.output_model is not None

    # 读工具：effect=read，permission=plan:read
    for name in (GET_PLAN_TOOL, LIST_PLANS_TOOL):
        policy = by_name[name].policy
        assert policy.effect == "read"
        assert policy.permission == PLAN_READ_PERMISSION
        assert policy.needs_approval is False

    # 写工具：effect=idempotent_write（免人工审批），permission=plan:write
    for name in (
        CREATE_PLAN_TOOL,
        UPDATE_PLAN_STEP_TOOL,
        PATCH_PLAN_TOOL,
        REPLAN_TOOL,
        CANCEL_PLAN_TOOL,
    ):
        policy = by_name[name].policy
        assert policy.effect == "idempotent_write"
        assert policy.permission == PLAN_WRITE_PERMISSION
        assert policy.needs_approval is False
        assert policy.needs_confirmation is False

    # create_plan / replan 内部会调 LLM：长超时且禁止执行层重放
    for name in (CREATE_PLAN_TOOL, REPLAN_TOOL):
        policy = by_name[name].policy
        assert policy.timeout_s == PLAN_LLM_TIMEOUT_S
        assert policy.max_retries == 0
        assert policy.retry_eligible is False


def test_handlers_validate_inputs_with_pydantic() -> None:
    """入参不合法时先由 pydantic 拒绝（不会落库 / 调 LLM）。"""
    store = InMemoryPlanStore()
    tools = _tools(store, FakeDecomposeLLM([]))

    with pytest.raises(ValidationError):
        _run(tools[CREATE_PLAN_TOOL].handler, {"goal": ""}, _ctx())
    with pytest.raises(ValidationError):
        _run(
            tools[UPDATE_PLAN_STEP_TOOL].handler,
            {"plan_id": "plan-1", "step_id": "s1"},
            _ctx(),
        )


# ---------------------------------------------------------------- create_plan


def test_create_plan_parses_llm_steps_and_persists() -> None:
    """create_plan：带围栏/多余字段的拆解结果被归一化，入库归属当前会话。"""
    store = InMemoryPlanStore()
    content = (
        "```json\n"
        + _steps_json(
            [
                {
                    "id": "step-1",
                    "objective": "查询门店",
                    "depends_on": [],
                    "success_criteria": ["拿到门店列表"],
                    # 模型试图注入运行期字段：白名单归一化后必须被丢弃
                    "status": "completed",
                    "attempts": 99,
                },
                {
                    "id": "step-2",
                    "objective": "下单",
                    "depends_on": ["step-1"],
                    "success_criteria": ["下单成功"],
                },
            ]
        )
        + "\n```\n以上是步骤。"
    )
    llm = FakeDecomposeLLM([ChatResponse(content=content)])
    tools = _tools(store, llm)

    result = _run(
        tools[CREATE_PLAN_TOOL].handler,
        {"goal": " 帮我点咖啡 ", "constraints": [" 只读 ", "   "]},
        _ctx(),
    )

    assert result["ok"] is True
    plan_id = result["plan_id"]
    assert plan_id.startswith("plan-")
    assert plan_id in result["summary"]
    assert "状态=active" in result["summary"]
    assert result["plan"]["ready_steps"] == ["step-1"]
    assert result["plan"]["completed_steps"] == 0
    assert result["plan"]["total_steps"] == 2

    persisted = store.get_plan(plan_id)
    assert persisted is not None
    assert persisted.goal == "帮我点咖啡"
    assert persisted.constraints == ["只读"]
    assert persisted.trace_id == "trace-1"
    assert persisted.user_id == "cust-1001"
    assert persisted.tenant_id == "tenant_a"
    assert persisted.max_revisions == 2
    assert [step.status for step in persisted.steps] == ["pending", "pending"]
    assert persisted.steps[0].attempts == 0

    request = llm.requests[0]
    assert request["messages"][0] == {
        "role": "system",
        "content": DECOMPOSE_SYSTEM_PROMPT,
    }
    user_prompt = request["messages"][1]["content"]
    assert "目标：帮我点咖啡" in user_prompt
    assert "- 只读" in user_prompt
    assert request["temperature"] == 0.0
    assert "tools" not in request


def test_create_plan_uses_max_revisions_override_and_default() -> None:
    """max_revisions：入参优先，缺省用 build_plan_tools 注入的默认值。"""
    store = InMemoryPlanStore()
    llm = FakeDecomposeLLM([ChatResponse(content=_steps_json([_simple_step()]))])
    tools = _tools(store, llm)
    result = _run(
        tools[CREATE_PLAN_TOOL].handler,
        {"goal": "目标", "max_revisions": 0},
        _ctx(),
    )
    plan = store.get_plan(result["plan_id"])
    assert plan is not None and plan.max_revisions == 0

    custom_store = InMemoryPlanStore()
    custom_llm = FakeDecomposeLLM(
        [ChatResponse(content=_steps_json([_simple_step()]))]
    )
    custom_tools = {
        tool.name: tool
        for tool in build_plan_tools(
            custom_store, llm=custom_llm, default_max_revisions=5
        )
    }
    custom_result = _run(
        custom_tools[CREATE_PLAN_TOOL].handler, {"goal": "目标"}, _ctx()
    )
    custom_plan = custom_store.get_plan(custom_result["plan_id"])
    assert custom_plan is not None and custom_plan.max_revisions == 5


def test_create_plan_rejects_active_plan_before_calling_llm() -> None:
    """同会话已有活跃计划时拒绝新建，且不调用拆解 LLM。"""
    store = InMemoryPlanStore()
    existing = store.create_plan(
        goal="已有计划", steps=[_spec("s1")], trace_id="trace-1"
    )
    llm = FakeDecomposeLLM([])
    tools = _tools(store, llm)

    error = _expect_error(
        PLAN_ALREADY_ACTIVE,
        tools[CREATE_PLAN_TOOL].handler,
        {"goal": "新计划"},
        _ctx(),
    )
    assert existing.plan_id in error.message
    assert error.retry_scope == "never"
    assert llm.requests == []

    # 其它会话不受该计划影响
    ok_llm = FakeDecomposeLLM([ChatResponse(content=_steps_json([_simple_step()]))])
    other_tools = _tools(store, ok_llm)
    result = _run(
        other_tools[CREATE_PLAN_TOOL].handler, {"goal": "另一会话"}, _ctx("trace-2")
    )
    assert result["ok"] is True


def test_create_plan_rejects_blank_goal_and_missing_llm() -> None:
    """空白 goal 与未注入 LLM 都在调模型前拒绝。"""
    store = InMemoryPlanStore()
    llm = FakeDecomposeLLM([])
    tools = _tools(store, llm)

    _expect_error(
        "PLAN_REQUIRES_GOAL",
        tools[CREATE_PLAN_TOOL].handler,
        {"goal": "   "},
        _ctx(),
    )
    assert llm.requests == []

    no_llm_tools = _tools(InMemoryPlanStore(), None)
    error = _expect_error(
        PLAN_LLM_UNAVAILABLE,
        no_llm_tools[CREATE_PLAN_TOOL].handler,
        {"goal": "目标"},
        _ctx(),
    )
    assert error.retry_scope == "never"


@pytest.mark.parametrize(
    "content",
    [
        "",
        "这不是 JSON",
        '{"steps": []}',
        '{"steps": "oops"}',
        '{"steps": [{"id": "s1"}]}',
        '{"steps": [{"id": "s1", "objective": "ok", "depends_on": "s0"}]}',
        _steps_json([_simple_step(f"step-{i}") for i in range(PLAN_MAX_STEPS + 1)]),
    ],
)
def test_create_plan_rejects_invalid_decompose_outputs(content: str) -> None:
    """拆解结果结构不合法统一映射为 PLAN_DECOMPOSE_INVALID（不落库）。"""
    store = InMemoryPlanStore()
    llm = FakeDecomposeLLM([ChatResponse(content=content)])
    tools = _tools(store, llm)

    error = _expect_error(
        PLAN_DECOMPOSE_INVALID,
        tools[CREATE_PLAN_TOOL].handler,
        {"goal": "目标"},
        _ctx(),
    )
    assert error.retry_scope == "new_args"
    assert store.list_plans() == []


def test_create_plan_maps_truncated_and_empty_responses() -> None:
    """stop_reason=length 或空响应都按拆解结果不合法处理。"""
    for response in (
        ChatResponse(content=None, stop_reason="length"),
        ChatResponse(content="   ", stop_reason="stop"),
    ):
        store = InMemoryPlanStore()
        llm = FakeDecomposeLLM([response])
        tools = _tools(store, llm)
        error = _expect_error(
            PLAN_DECOMPOSE_INVALID,
            tools[CREATE_PLAN_TOOL].handler,
            {"goal": "目标"},
            _ctx(),
        )
        assert error.retry_scope == "new_args"


@pytest.mark.parametrize(
    ("exc", "expected_scope"),
    [
        (
            LLMError("network down", kind=LLMErrorKind.NETWORK, retryable=True),
            "after_recovery",
        ),
        (
            LLMQuotaExceeded("quota", scope="session", limit=10, used=20),
            "never",
        ),
        (
            LLMError("bad key", kind=LLMErrorKind.AUTH, retryable=False),
            "never",
        ),
    ],
)
def test_create_plan_maps_llm_errors_to_business_errors(
    exc: Exception,
    expected_scope: str,
) -> None:
    """拆解 LLM 异常按错误类型映射 retry_scope（网关已重试，不再自动重试）。"""
    store = InMemoryPlanStore()
    llm = FakeDecomposeLLM([exc])
    tools = _tools(store, llm)

    error = _expect_error(
        PLAN_DECOMPOSE_FAILED,
        tools[CREATE_PLAN_TOOL].handler,
        {"goal": "目标"},
        _ctx(),
    )
    assert error.retry_scope == expected_scope
    assert store.list_plans() == []


def test_create_plan_maps_aborted_response_without_signal() -> None:
    """provider 返回 stop_reason=aborted 但无 signal 时也按拆解失败处理。"""
    store = InMemoryPlanStore()
    llm = FakeDecomposeLLM([ChatResponse(content=None, stop_reason="aborted")])
    tools = _tools(store, llm)

    error = _expect_error(
        PLAN_DECOMPOSE_FAILED,
        tools[CREATE_PLAN_TOOL].handler,
        {"goal": "目标"},
        _ctx(),
    )
    assert error.retry_scope == "after_recovery"


@pytest.mark.parametrize(
    ("steps", "expected_code"),
    [
        (
            [
                {"id": "s1", "objective": "a"},
                {"id": "s1", "objective": "b"},
            ],
            "PLAN_DUPLICATE_STEP",
        ),
        (
            [{"id": "s1", "objective": "a", "depends_on": ["ghost"]}],
            "PLAN_UNKNOWN_DEPENDENCY",
        ),
        (
            [
                {"id": "s1", "objective": "a", "depends_on": ["s2"]},
                {"id": "s2", "objective": "b", "depends_on": ["s1"]},
            ],
            "PLAN_DEPENDENCY_CYCLE",
        ),
    ],
)
def test_create_plan_propagates_store_graph_errors(
    steps: list[dict[str, Any]],
    expected_code: str,
) -> None:
    """拆解出的 DAG 不合法时由 Store 校验拒绝（错误码透传给模型）。"""
    store = InMemoryPlanStore()
    llm = FakeDecomposeLLM([ChatResponse(content=_steps_json(steps))])
    tools = _tools(store, llm)

    error = _expect_error(
        expected_code,
        tools[CREATE_PLAN_TOOL].handler,
        {"goal": "目标"},
        _ctx(),
    )
    assert error.retry_scope == "new_args"
    assert store.list_plans() == []


def test_create_plan_aborts_cooperatively() -> None:
    """已中止信号在调模型前快速退出；调用中变为中止也在返回后检查退出。"""
    store = InMemoryPlanStore()
    controller = AbortController()
    controller.abort("user")
    llm = FakeDecomposeLLM([ChatResponse(content=_steps_json([_simple_step()]))])
    tools = _tools(store, llm)

    with pytest.raises(asyncio.CancelledError):
        _run(
            tools[CREATE_PLAN_TOOL].handler,
            {"goal": "目标"},
            _ctx(signal=controller.signal),
        )
    assert llm.requests == []
    assert store.list_plans() == []

    class _AbortingLLM(FakeDecomposeLLM):
        def __init__(self, ctrl: AbortController) -> None:
            super().__init__([])
            self._ctrl = ctrl

        async def complete(
            self, messages: Sequence[Message], **kwargs: Any
        ) -> ChatResponse:
            self.requests.append({"messages": list(messages), **kwargs})
            self._ctrl.abort("user")
            return ChatResponse(content=_steps_json([_simple_step()]))

    mid_controller = AbortController()
    mid_tools = _tools(InMemoryPlanStore(), _AbortingLLM(mid_controller))
    with pytest.raises(asyncio.CancelledError):
        _run(
            mid_tools[CREATE_PLAN_TOOL].handler,
            {"goal": "目标"},
            _ctx(signal=mid_controller.signal),
        )


# ---------------------------------------------------------------- get/list


def test_get_plan_returns_snapshot_and_events_or_none() -> None:
    """get_plan：缺省取活跃计划；显式 id 需归属当前会话；无计划返回 None。"""
    store = InMemoryPlanStore()
    tools = _tools(store)

    empty = _run(tools[GET_PLAN_TOOL].handler, {}, _ctx())
    assert empty == {"ok": True, "plan": None, "events": []}

    plan = store.create_plan(
        goal="点单",
        steps=[_spec("s1"), _spec("s2", depends_on=("s1",))],
        trace_id="trace-1",
    )
    store.start_step(plan.plan_id, "s1")

    by_id = _run(
        tools[GET_PLAN_TOOL].handler, {"plan_id": plan.plan_id}, _ctx()
    )
    assert by_id["plan"]["plan_id"] == plan.plan_id
    assert by_id["plan"]["ready_steps"] == []
    assert [event["event_type"] for event in by_id["events"]] == [
        "created",
        "step_started",
    ]

    active = _run(tools[GET_PLAN_TOOL].handler, {}, _ctx())
    assert active["plan"]["plan_id"] == plan.plan_id

    # 其它会话 / 不存在的 id：按不存在处理
    assert _run(
        tools[GET_PLAN_TOOL].handler, {"plan_id": plan.plan_id}, _ctx("trace-other")
    )["plan"] is None
    assert _run(
        tools[GET_PLAN_TOOL].handler, {"plan_id": "plan-missing"}, _ctx()
    )["plan"] is None


def test_list_plans_filters_session_status_and_limit() -> None:
    """list_plans：按当前 trace 限定、支持状态过滤与条数上限。"""
    store = InMemoryPlanStore()
    first = store.create_plan(goal="计划一", steps=[_spec("s1")], trace_id="trace-1")
    store.create_plan(goal="计划二", steps=[_spec("s1")], trace_id="trace-2")
    third = store.create_plan(goal="计划三", steps=[_spec("s1")], trace_id="trace-1")
    store.cancel_plan(third.plan_id, "取消")
    tools = _tools(store)

    all_plans = _run(tools[LIST_PLANS_TOOL].handler, {}, _ctx())
    assert {item["plan_id"] for item in all_plans["plans"]} == {
        first.plan_id,
        third.plan_id,
    }
    assert all(item["goal"] != "计划二" for item in all_plans["plans"])

    active = _run(
        tools[LIST_PLANS_TOOL].handler, {"status": "active"}, _ctx()
    )
    assert [item["plan_id"] for item in active["plans"]] == [first.plan_id]

    cancelled = _run(
        tools[LIST_PLANS_TOOL].handler, {"status": "cancelled"}, _ctx()
    )
    assert [item["plan_id"] for item in cancelled["plans"]] == [third.plan_id]

    limited = _run(tools[LIST_PLANS_TOOL].handler, {"limit": 1}, _ctx())
    assert len(limited["plans"]) == 1

    other = _run(tools[LIST_PLANS_TOOL].handler, {}, _ctx("trace-2"))
    assert [item["goal"] for item in other["plans"]] == ["计划二"]


# ---------------------------------------------------------------- update_plan_step


def test_update_plan_step_dispatches_and_truncates_observation() -> None:
    """update_plan_step 分派状态迁移；observation 落库前限长。"""
    store = InMemoryPlanStore()
    plan = store.create_plan(
        goal="两步任务",
        steps=[_spec("s1"), _spec("s2", depends_on=("s1",))],
        trace_id="trace-1",
    )
    tools = _tools(store)

    started = _run(
        tools[UPDATE_PLAN_STEP_TOOL].handler,
        {"plan_id": plan.plan_id, "step_id": "s1", "action": "start"},
        _ctx(),
    )
    assert started["plan"]["steps"][0]["status"] == "in_progress"
    assert started["plan"]["steps"][0]["attempts"] == 1

    error = _expect_error(
        "PLAN_COMPLETION_REQUIRES_OBSERVATION",
        tools[UPDATE_PLAN_STEP_TOOL].handler,
        {"plan_id": plan.plan_id, "step_id": "s1", "action": "complete"},
        _ctx(),
    )
    assert error.retry_scope == "new_args"

    long_observation = "x" * (PLAN_OBSERVATION_MAX_CHARS + 100)
    completed = _run(
        tools[UPDATE_PLAN_STEP_TOOL].handler,
        {
            "plan_id": plan.plan_id,
            "step_id": "s1",
            "action": "complete",
            "observation": long_observation,
        },
        _ctx(),
    )
    stored_observation = completed["plan"]["steps"][0]["observations"][0]
    assert len(stored_observation) == PLAN_OBSERVATION_MAX_CHARS
    assert stored_observation.endswith("...")
    assert completed["plan"]["ready_steps"] == ["s2"]

    # 归属不符 / 不存在 -> PLAN_NOT_FOUND
    _expect_error(
        "PLAN_NOT_FOUND",
        tools[UPDATE_PLAN_STEP_TOOL].handler,
        {"plan_id": plan.plan_id, "step_id": "s2", "action": "start"},
        _ctx("trace-other"),
    )
    _expect_error(
        "PLAN_NOT_FOUND",
        tools[UPDATE_PLAN_STEP_TOOL].handler,
        {"plan_id": "plan-missing", "step_id": "s1", "action": "start"},
        _ctx(),
    )


def test_update_plan_step_fail_and_block() -> None:
    """fail / block 写入原因；空 reason 由 Store 回退默认说明。"""
    store = InMemoryPlanStore()
    plan = store.create_plan(
        goal="异常路径",
        steps=[_spec("s1"), _spec("s2"), _spec("s3")],
        trace_id="trace-1",
    )
    tools = _tools(store)

    failed = _run(
        tools[UPDATE_PLAN_STEP_TOOL].handler,
        {
            "plan_id": plan.plan_id,
            "step_id": "s1",
            "action": "fail",
            "reason": "接口报库存不足",
        },
        _ctx(),
    )
    assert failed["plan"]["steps"][0]["status"] == "failed"
    assert failed["plan"]["steps"][0]["last_error"] == "接口报库存不足"

    blocked = _run(
        tools[UPDATE_PLAN_STEP_TOOL].handler,
        {
            "plan_id": plan.plan_id,
            "step_id": "s2",
            "action": "block",
            "reason": "缺少权限",
        },
        _ctx(),
    )
    assert blocked["plan"]["steps"][1]["status"] == "blocked"
    assert blocked["plan"]["steps"][1]["last_error"] == "缺少权限"

    defaulted = _run(
        tools[UPDATE_PLAN_STEP_TOOL].handler,
        {
            "plan_id": plan.plan_id,
            "step_id": "s3",
            "action": "fail",
            "reason": "   ",
        },
        _ctx(),
    )
    assert defaulted["plan"]["steps"][2]["last_error"] == "未提供失败原因"


# ---------------------------------------------------------------- patch/cancel


def test_patch_plan_handler_rebuilds_nested_models() -> None:
    """patch_plan：从平铺 dict 重建嵌套模型，Store 原子改接下游依赖。"""
    store = InMemoryPlanStore()
    plan = store.create_plan(
        goal="替换步骤",
        steps=[_spec("s1"), _spec("s2", depends_on=("s1",))],
        trace_id="trace-1",
    )
    tools = _tools(store)

    result = _run(
        tools[PATCH_PLAN_TOOL].handler,
        {
            "plan_id": plan.plan_id,
            "reason": "换一种查询方式",
            "expected_version": 1,
            "replace_step": {
                "old_step_id": "s1",
                "new_step": {
                    "id": "s1b",
                    "objective": "换用新接口查询",
                    "success_criteria": ["拿到门店"],
                },
            },
        },
        _ctx(),
    )
    snapshot = result["plan"]
    assert snapshot["version"] == 2
    assert snapshot["revision_count"] == 1
    assert [step["id"] for step in snapshot["steps"]] == ["s1", "s1b", "s2"]
    assert snapshot["steps"][0]["status"] == "skipped"
    assert snapshot["steps"][2]["depends_on"] == ["s1b"]
    assert snapshot["ready_steps"] == ["s1b"]

    _expect_error(
        "PLAN_VERSION_CONFLICT",
        tools[PATCH_PLAN_TOOL].handler,
        {
            "plan_id": plan.plan_id,
            "reason": "过期版本",
            "expected_version": 1,
            "add_steps": [{"id": "s3", "objective": "追加"}],
        },
        _ctx(),
    )
    _expect_error(
        "PLAN_NOT_FOUND",
        tools[PATCH_PLAN_TOOL].handler,
        {
            "plan_id": plan.plan_id,
            "reason": "跨会话",
            "expected_version": 2,
            "add_steps": [{"id": "s3", "objective": "追加"}],
        },
        _ctx("trace-other"),
    )


def test_cancel_plan_handler_and_errors() -> None:
    """cancel_plan：终止保留记录、重复取消幂等；空理由/已完成/跨会话被拒。"""
    store = InMemoryPlanStore()
    plan = store.create_plan(goal="待取消", steps=[_spec("s1")], trace_id="trace-1")
    tools = _tools(store)

    cancelled = _run(
        tools[CANCEL_PLAN_TOOL].handler,
        {"plan_id": plan.plan_id, "reason": "做不了"},
        _ctx(),
    )
    assert cancelled["plan"]["status"] == "cancelled"

    again = _run(
        tools[CANCEL_PLAN_TOOL].handler,
        {"plan_id": plan.plan_id, "reason": "再次取消"},
        _ctx(),
    )
    assert again["plan"]["status"] == "cancelled"

    _expect_error(
        "PLAN_NOT_FOUND",
        tools[CANCEL_PLAN_TOOL].handler,
        {"plan_id": plan.plan_id, "reason": "跨会话"},
        _ctx("trace-other"),
    )

    active = store.create_plan(goal="空理由", steps=[_spec("s1")], trace_id="trace-1")
    _expect_error(
        "PLAN_CANCEL_REQUIRES_REASON",
        tools[CANCEL_PLAN_TOOL].handler,
        {"plan_id": active.plan_id, "reason": "   "},
        _ctx(),
    )

    completed = store.create_plan(
        goal="已完成", steps=[_spec("s1")], trace_id="trace-1"
    )
    store.start_step(completed.plan_id, "s1")
    store.complete_step(completed.plan_id, "s1", "完成")
    _expect_error(
        "PLAN_NOT_ACTIVE",
        tools[CANCEL_PLAN_TOOL].handler,
        {"plan_id": completed.plan_id, "reason": "想取消"},
        _ctx(),
    )


# ---------------------------------------------------------------- replan


@pytest.mark.parametrize(
    ("overrides", "expected_code"),
    [
        ({"expected_version": 99}, "PLAN_VERSION_CONFLICT"),
        ({"reason": "   "}, "PLAN_REVISION_REQUIRES_REASON"),
    ],
)
def test_replan_prechecks_skip_llm_call(
    overrides: dict[str, Any],
    expected_code: str,
) -> None:
    """replan 预检失败在调 LLM 前拒绝（版本/理由）。"""
    store = InMemoryPlanStore()
    plan = store.create_plan(goal="目标", steps=[_spec("s1")], trace_id="trace-1")
    llm = FakeDecomposeLLM([])
    tools = _tools(store, llm)
    params: dict[str, Any] = {
        "plan_id": plan.plan_id,
        "reason": "路线失效",
        "expected_version": 1,
    }
    params.update(overrides)

    error = _expect_error(
        expected_code, tools[REPLAN_TOOL].handler, params, _ctx()
    )
    assert error.retry_scope == "new_args"
    assert llm.requests == []


def test_replan_prechecks_unknown_foreign_cancelled_budget_and_no_llm() -> None:
    """replan 预检：不存在/跨会话/已完成取消/预算耗尽/无 LLM 都不调模型。"""
    store = InMemoryPlanStore()
    llm = FakeDecomposeLLM([])
    tools = _tools(store, llm)

    _expect_error(
        "PLAN_NOT_FOUND",
        tools[REPLAN_TOOL].handler,
        {"plan_id": "plan-missing", "reason": "x", "expected_version": 1},
        _ctx(),
    )

    plan = store.create_plan(goal="目标", steps=[_spec("s1")], trace_id="trace-1")
    _expect_error(
        "PLAN_NOT_FOUND",
        tools[REPLAN_TOOL].handler,
        {"plan_id": plan.plan_id, "reason": "x", "expected_version": 1},
        _ctx("trace-other"),
    )

    no_budget = store.create_plan(
        goal="无预算",
        steps=[_spec("s1")],
        trace_id="trace-budget",
        max_revisions=0,
    )
    _expect_error(
        "PLAN_MAX_REVISIONS_EXCEEDED",
        tools[REPLAN_TOOL].handler,
        {"plan_id": no_budget.plan_id, "reason": "x", "expected_version": 1},
        _ctx("trace-budget"),
    )

    cancelled = store.create_plan(
        goal="已取消", steps=[_spec("s1")], trace_id="trace-cancel"
    )
    store.cancel_plan(cancelled.plan_id, "取消")
    _expect_error(
        "PLAN_NOT_ACTIVE",
        tools[REPLAN_TOOL].handler,
        {"plan_id": cancelled.plan_id, "reason": "x", "expected_version": 1},
        _ctx("trace-cancel"),
    )

    assert llm.requests == []

    # 预检都通过但 llm 未注入 -> PLAN_LLM_UNAVAILABLE
    no_llm_tools = _tools(store, None)
    error = _expect_error(
        PLAN_LLM_UNAVAILABLE,
        no_llm_tools[REPLAN_TOOL].handler,
        {"plan_id": plan.plan_id, "reason": "x", "expected_version": 1},
        _ctx(),
    )
    assert error.retry_scope == "never"


def test_replan_success_preserves_completed_and_replaces_rest() -> None:
    """replan：保留已完成步骤，用 LLM 新步骤替换未完成路线，提示含观测与原因。"""
    store = InMemoryPlanStore()
    plan = store.create_plan(
        goal="点单",
        constraints=["只读"],
        steps=[
            _spec("s1"),
            _spec("s2"),
            _spec("s3", depends_on=("s2",)),
        ],
        trace_id="trace-1",
    )
    store.start_step(plan.plan_id, "s1")
    store.complete_step(plan.plan_id, "s1", "已拿到门店列表")

    new_steps = [
        {
            "id": "s2b",
            "objective": "换接口查询菜单",
            "depends_on": ["s1"],
            "success_criteria": ["拿到菜单"],
        },
        {
            "id": "s3b",
            "objective": "下单",
            "depends_on": ["s2b"],
            "success_criteria": ["下单成功"],
        },
    ]
    llm = FakeDecomposeLLM([ChatResponse(content=_steps_json(new_steps))])
    tools = _tools(store, llm)

    result = _run(
        tools[REPLAN_TOOL].handler,
        {
            "plan_id": plan.plan_id,
            "reason": "原 s2 接口下线",
            "expected_version": 1,
            "hint": "改用备用接口",
        },
        _ctx(),
    )

    snapshot = result["plan"]
    assert snapshot["version"] == 2
    assert snapshot["revision_count"] == 1
    assert [step["id"] for step in snapshot["steps"]] == ["s1", "s2b", "s3b"]
    assert snapshot["steps"][0]["status"] == "completed"
    assert snapshot["ready_steps"] == ["s2b"]
    events = store.list_events(plan.plan_id)
    assert events[-1].event_type == "replanned"
    assert events[-1].payload["replaced"] == ["s2", "s3"]

    request = llm.requests[0]
    assert request["messages"][0] == {
        "role": "system",
        "content": DECOMPOSE_SYSTEM_PROMPT,
    }
    user_prompt = request["messages"][1]["content"]
    assert "目标：点单" in user_prompt
    assert "- 只读" in user_prompt
    assert "已拿到门店列表" in user_prompt
    assert "可作为依赖的已完成步骤 id：s1" in user_prompt
    assert "原路线失效原因：原 s2 接口下线" in user_prompt
    assert "方向提示：改用备用接口" in user_prompt


def test_replan_invalid_json_keeps_plan_unchanged() -> None:
    """replan 拆解结果不合法：报 PLAN_DECOMPOSE_INVALID，计划保持不变。"""
    store = InMemoryPlanStore()
    plan = store.create_plan(
        goal="目标", steps=[_spec("s1"), _spec("s2")], trace_id="trace-1"
    )
    llm = FakeDecomposeLLM([ChatResponse(content="不是 JSON")])
    tools = _tools(store, llm)

    error = _expect_error(
        PLAN_DECOMPOSE_INVALID,
        tools[REPLAN_TOOL].handler,
        {"plan_id": plan.plan_id, "reason": "路线失效", "expected_version": 1},
        _ctx(),
    )
    assert error.retry_scope == "new_args"
    unchanged = store.get_plan(plan.plan_id)
    assert unchanged is not None
    assert unchanged.version == 1
    assert [step.id for step in unchanged.steps] == ["s1", "s2"]


# ---------------------------------------------------------------- 工具链挂载


def test_toolchain_mounts_plan_tools_and_finish_task_precheck() -> None:
    """plan_store 非空时：挂载七个计划工具 + 给 finish_task 挂计划完成预检查。"""
    store = InMemoryPlanStore()
    chain = build_toolchain(
        options=ToolchainOptions(
            include_local=True,
            include_mcp=False,
            plan_store=store,
        )
    )

    assert len(chain.tool_names) == 11
    for name in PLAN_TOOL_NAMES:
        assert name in chain.tool_names
    assert PLAN_READ_PERMISSION in chain.permissions
    assert PLAN_WRITE_PERMISSION in chain.permissions
    assert PLAN_STORE_DEPENDENCY in chain.healthy_dependencies
    assert chain.snapshot.tools[FINISH_TASK_TOOL_NAME].precheck is not None

    # 未挂计划库时：只有本地 4 个工具，finish_task 没有计划预检查
    plain = build_toolchain(
        options=ToolchainOptions(include_local=True, include_mcp=False)
    )
    assert len(plain.tool_names) == 4
    assert plain.snapshot.tools[FINISH_TASK_TOOL_NAME].precheck is None


def test_plan_tools_respect_permission_allowlist() -> None:
    """权限白名单不含 plan:* 时，计划工具被摘除且不授予权限。"""
    store = InMemoryPlanStore()
    chain = build_toolchain(
        options=ToolchainOptions(
            include_local=True,
            include_mcp=False,
            plan_store=store,
            allowlist=frozenset({"profile:read"}),
        )
    )

    assert set(chain.tool_names) == {
        "local_get_user_location",
        "local_get_drink_preference",
    }
    assert PLAN_READ_PERMISSION not in chain.permissions
    assert PLAN_WRITE_PERMISSION not in chain.permissions
    for name in PLAN_TOOL_NAMES:
        assert name in chain.grants.denied_names


def test_runtime_invokes_plan_read_tools() -> None:
    """经 ToolRuntime 调计划读工具：按当前上下文 trace 返回受控结果。"""
    store = InMemoryPlanStore()
    plan = store.create_plan(
        goal="点咖啡", steps=[_spec("s1")], trace_id="trace-runtime"
    )
    chain = build_toolchain(
        options=ToolchainOptions(
            include_local=True,
            include_mcp=False,
            plan_store=store,
            trace_id="trace-runtime",
        )
    )
    list_call = ToolCall(id="call-list", name=LIST_PLANS_TOOL, arguments={})
    result = asyncio.run(
        chain.runtime.invoke(chain.snapshot, list_call, chain.context)
    )
    assert result.is_error is False
    assert result.payload["ok"] is True
    assert [item["plan_id"] for item in result.payload["plans"]] == [plan.plan_id]

    get_call = ToolCall(id="call-get", name=GET_PLAN_TOOL, arguments={})
    get_result = asyncio.run(
        chain.runtime.invoke(chain.snapshot, get_call, chain.context)
    )
    assert get_result.is_error is False
    assert get_result.payload["plan"]["plan_id"] == plan.plan_id


def test_runtime_create_plan_without_llm_returns_business_error() -> None:
    """工具链未注入 plan_llm 时，经 runtime 调 create_plan 得到可读业务错误。"""
    store = InMemoryPlanStore()
    chain = build_toolchain(
        options=ToolchainOptions(
            include_local=True,
            include_mcp=False,
            plan_store=store,
            plan_llm=None,
            trace_id="trace-runtime",
        )
    )
    call = ToolCall(id="call-create", name=CREATE_PLAN_TOOL, arguments={"goal": "点咖啡"})

    result = asyncio.run(
        chain.runtime.invoke(chain.snapshot, call, chain.context)
    )

    assert result.is_error is True
    assert result.error is not None
    assert result.error.code == PLAN_LLM_UNAVAILABLE


# ---------------------------------------------------------------- finish_task 闸门


def test_finish_task_precheck_rejects_active_plan_until_completed() -> None:
    """存在活跃未完成计划时 finish_task 被业务预检查拦下；计划完成后放行。"""
    store = InMemoryPlanStore()
    plan = store.create_plan(
        goal="点一杯咖啡",
        steps=[_spec("s1"), _spec("s2", depends_on=("s1",))],
        trace_id="trace-gate",
    )
    chain = build_toolchain(
        options=ToolchainOptions(
            include_local=True,
            include_mcp=False,
            plan_store=store,
            trace_id="trace-gate",
        )
    )
    call = ToolCall(
        id="call-finish",
        name=FINISH_TASK_TOOL_NAME,
        arguments={"message": "已完成"},
    )

    blocked = asyncio.run(chain.runtime.invoke(chain.snapshot, call, chain.context))
    assert blocked.is_error is True
    assert blocked.error is not None
    assert blocked.error.code == "PLAN_NOT_COMPLETED"
    assert plan.plan_id in blocked.error.message
    assert "s1" in blocked.error.message

    # 推进完所有步骤 -> 计划自动 completed -> finish_task 放行
    store.start_step(plan.plan_id, "s1")
    store.complete_step(plan.plan_id, "s1", "观测一")
    store.start_step(plan.plan_id, "s2")
    store.complete_step(plan.plan_id, "s2", "观测二")

    allowed = asyncio.run(chain.runtime.invoke(chain.snapshot, call, chain.context))
    assert allowed.is_error is False
    assert allowed.payload["completed"] is True


def test_finish_task_plan_gate_unit_cases() -> None:
    """预检查单元测试：无计划/已完成/已取消/其它 trace 放行，未完成拒绝。"""
    store: PlanStore = InMemoryPlanStore()
    gate = make_finish_task_plan_gate(store)
    context = _ctx(trace_id="trace-gate")

    assert asyncio.run(gate({}, context)) is None

    plan = store.create_plan(
        goal="任务",
        steps=[_spec("s1"), _spec("s2", depends_on=("s1",))],
        trace_id="trace-gate",
    )
    with pytest.raises(ToolBusinessError) as excinfo:
        asyncio.run(gate({}, context))
    error = excinfo.value
    assert error.code == "PLAN_NOT_COMPLETED"
    assert error.retry_scope == "new_args"
    assert plan.plan_id in error.message
    assert "s1" in error.message and "s2" in error.message

    # 其它会话的上下文不受该计划约束
    assert asyncio.run(gate({}, _ctx(trace_id="trace-other"))) is None

    # 取消计划后放行
    store.cancel_plan(plan.plan_id, "不做了")
    assert asyncio.run(gate({}, context)) is None

    # 完成计划后同样放行
    second = store.create_plan(goal="另一个任务", steps=[_spec("a")], trace_id="trace-gate")
    store.start_step(second.plan_id, "a")
    store.complete_step(second.plan_id, "a", "完成")
    assert asyncio.run(gate({}, context)) is None


# ---------------------------------------------------------------- 进度卡与游标


def test_ready_steps_snapshot_and_card_rendering() -> None:
    """就绪步骤、计划快照、摘要与进度卡反映运行期事实。"""
    store = InMemoryPlanStore()
    plan = store.create_plan(
        goal="完成点单",
        constraints=["只操作 tenant_a"],
        steps=[
            StepSpec(
                id="s1",
                objective="查询门店",
                success_criteria=["拿到门店列表"],
            ),
            _spec("s2", depends_on=("s1",)),
            _spec("s3", depends_on=("s2",)),
        ],
        trace_id="trace-1",
    )

    assert ready_step_ids(plan) == ["s1"]
    snapshot = render_snapshot(plan)
    assert snapshot.ready_steps == ["s1"]
    assert snapshot.completed_steps == 0
    assert snapshot.total_steps == 3
    assert snapshot.max_revisions == plan.max_revisions

    summary = render_summary(plan)
    assert plan.plan_id in summary
    assert "状态=active" in summary
    assert "进度 0/3" in summary
    assert "v1" in summary

    card = render_card(plan)
    assert card is not None
    assert "约束：只操作 tenant_a" in card
    assert "可执行步骤：" in card
    assert "- s1：查询门店（验收：拿到门店列表）" in card
    assert "- s2" not in card  # 未就绪步骤不进进度卡

    # 进行中步骤显示
    started = store.start_step(plan.plan_id, "s1")
    card_started = render_card(started)
    assert card_started is not None
    assert "进行中：s1 查询门店" in card_started

    # 完成 s1 后 s2 就绪
    after_s1 = store.complete_step(plan.plan_id, "s1", "拿到 3 家门店")
    assert completed_count(after_s1) == 1
    assert ready_step_ids(after_s1) == ["s2"]
    assert render_snapshot(after_s1).completed_steps == 1

    # 全部完成 -> 计划 completed，列表摘要同步
    store.start_step(plan.plan_id, "s2")
    store.complete_step(plan.plan_id, "s2", "完成 s2")
    store.start_step(plan.plan_id, "s3")
    done = store.complete_step(plan.plan_id, "s3", "完成 s3")
    assert done.status == "completed"
    summary_item = plan_summary(done)
    assert summary_item.status == "completed"
    assert summary_item.completed_steps == 3
    assert summary_item.total_steps == 3

    done_card = render_card(done)
    assert done_card is not None
    assert "状态=completed" in done_card
    assert "可执行步骤：" not in done_card
    assert render_card(None) is None


def test_plan_context_transform_and_plan_probe() -> None:
    """进度卡变换按 trace 取活跃计划；plan_probe 返回已完成步骤数。"""
    store = InMemoryPlanStore()
    transform = make_plan_context_transform(store, trace_id="trace-1")
    probe = make_plan_probe(store, trace_id="trace-1")
    base: list[Message] = [
        {"role": "system", "content": "base"},
        {"role": "user", "content": "你好"},
    ]

    # 无活跃计划：不注入进度卡（原样返回新列表）
    assert transform(base, None) == base  # type: ignore[arg-type]
    assert probe(None) is None  # type: ignore[arg-type]

    plan = store.create_plan(
        goal="任务",
        steps=[_spec("s1"), _spec("s2", depends_on=("s1",))],
        trace_id="trace-1",
    )
    injected = transform(base, None)  # type: ignore[arg-type]
    assert len(injected) == 2
    system_content = injected[0]["content"]
    assert plan.plan_id in system_content
    assert "当前计划状态" in system_content
    assert probe(None) == 0  # type: ignore[arg-type]

    store.start_step(plan.plan_id, "s1")
    store.complete_step(plan.plan_id, "s1", "完成 s1")
    assert probe(None) == 1  # type: ignore[arg-type]

    # 其它 trace 看不到这个计划
    other = make_plan_context_transform(store, trace_id="trace-other")
    assert other(base, None) == base  # type: ignore[arg-type]
    assert make_plan_probe(store, trace_id="trace-other")(None) is None  # type: ignore[arg-type]


def test_progress_guard_uses_plan_probe_to_reset_stagnation() -> None:
    """计划步骤完成（游标从 0 -> 1）被 ProgressGuard 视为强进展。"""

    from order_agent.agent.contracts import TurnReport
    from order_agent.agent.progress import ProgressGuard

    store = InMemoryPlanStore()
    plan = store.create_plan(
        goal="任务",
        steps=[_spec("s1"), _spec("s2", depends_on=("s1",))],
        trace_id="trace-1",
    )
    guard = ProgressGuard(
        stagnation_window=2,
        plan_probe=make_plan_probe(store, trace_id="trace-1"),
    )
    empty_report = TurnReport(round_no=1, will_continue=True, tool_calls=())

    # 第 1 轮：计划游标从 None -> 0，不构成"前进"，停滞 1
    assert guard.after_turn(empty_report) is None
    assert guard.streak == 1

    # 计划完成一步（0 -> 1）：强进展，停滞清零
    store.start_step(plan.plan_id, "s1")
    store.complete_step(plan.plan_id, "s1", "完成")
    second = TurnReport(round_no=2, will_continue=True, tool_calls=())
    assert guard.after_turn(second) is None
    assert guard.streak == 0
