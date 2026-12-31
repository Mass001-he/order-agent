"""PlanExecutor：计划状态的确定性推进与上下文渲染（无 LLM 调用）。

职责边界（把"确定性规则"与"模型决策"分开）：

- 模型（LLM）通过计划工具提案：create / update_step / patch / replan / cancel；
- PlanStore 托管状态迁移与不变量（见 planning/store.py）；
- 本模块提供**只读计算与装配辅助**：
  1. ready_steps：按 DAG 计算当前可开始的步骤（依赖全部 completed 的 pending）；
  2. render_snapshot：工具出参使用的只读快照（步骤 + 就绪列表 + 进度统计）；
  3. render_card：每轮注入给模型的「当前计划状态」进度卡文本；
  4. completed_count：给 ProgressGuard.plan_probe 的计划游标（计划推进维度）；
  5. make_plan_context_transform：AgentLoop 的上下文变换钩子（计划进度卡，
     对齐 pi 的 transformContext，不写对话历史）；
  6. make_finish_task_plan_gate：finish_task 的业务预检查——存在活跃未完成
     计划时拒绝收束（严格完成契约的硬约束，卡在 precheck 而非护栏：
     因为 terminal 判定早于 finish_turn 护栏）。

约束：本模块不写存储、不直接调模型；函数全部无副作用（可单测）。
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - 仅类型标注，避免 import 期依赖 agent 包
    from ..agent.contracts import RoundContext, TurnReport
    from ..agent.hooks import ContextTransform
    from ..llm.contracts import Message

from ..agent.hooks import append_system_context
from ..runtime.contracts import (
    BusinessPrecheck,
    ExecutionContext,
    ToolBusinessError,
)
from .contracts import (
    Plan,
    PlanEvent,
    PlanSnapshot,
    PlanStep,
    PlanSummary,
)
from .store import PlanStore

# 进度卡里计划状态的展示格式（固定、紧凑，避免占用过多上下文预算）
_PLAN_CARD_MAX_STEPS = 12


def ready_steps(plan: Plan) -> list[PlanStep]:
    """当前可以开始的步骤：自身 pending 且依赖全部 completed。

    skipped / failed / blocked 都不满足依赖（"跳过一步"不会让下游偷偷放行），
    这一步是纯查询、不改状态（状态迁移发生在 PlanStore.start_step）。
    """
    completed = {step.id for step in plan.steps if step.status == "completed"}
    return [
        step
        for step in plan.steps
        if step.status == "pending"
        and all(dep in completed for dep in step.depends_on)
    ]


def ready_step_ids(plan: Plan) -> list[str]:
    """当前就绪步骤的 id 列表（快照出参使用）。"""
    return [step.id for step in ready_steps(plan)]


def completed_count(plan: Plan) -> int:
    """已完成步骤数（ProgressGuard 计划游标 / 进度统计共用）。"""
    return sum(1 for step in plan.steps if step.status == "completed")


def render_snapshot(plan: Plan) -> PlanSnapshot:
    """生成模型可见的计划快照（工具出参使用）。"""
    return PlanSnapshot(
        plan_id=plan.plan_id,
        goal=plan.goal,
        constraints=list(plan.constraints),
        status=plan.status,
        version=plan.version,
        revision_count=plan.revision_count,
        max_revisions=plan.max_revisions,
        steps=[step.model_copy(deep=True) for step in plan.steps],
        ready_steps=ready_step_ids(plan),
        completed_steps=completed_count(plan),
        total_steps=len(plan.steps),
    )


def render_summary(plan: Plan) -> str:
    """一行计划摘要（create_plan 出参 summary / 进度卡头部使用）。"""
    done = completed_count(plan)
    total = len(plan.steps)
    return (
        f"计划 {plan.plan_id}：{plan.goal}（状态={plan.status}，"
        f"进度 {done}/{total}，版本 v{plan.version}，"
        f"修订 {plan.revision_count}/{plan.max_revisions}）"
    )


def plan_summary(plan: Plan) -> PlanSummary:
    """生成计划列表项摘要。"""
    return PlanSummary(
        plan_id=plan.plan_id,
        goal=plan.goal,
        status=plan.status,
        version=plan.version,
        completed_steps=completed_count(plan),
        total_steps=len(plan.steps),
    )


def render_card(plan: Plan | None) -> str | None:
    """生成每轮注入模型的「当前计划状态」进度卡文本；无计划返回 None。

    内容只反映运行期事实（plan_id / 状态 / 版本 / 进度 / 就绪步骤 /
    进行中步骤），供模型决定下一轮推进哪个步骤、是否需要 patch/replan。
    """
    if plan is None:
        return None
    lines = [render_summary(plan)]
    if plan.constraints:
        lines.append("约束：" + "；".join(plan.constraints))
    in_progress = [step for step in plan.steps if step.status == "in_progress"]
    if in_progress:
        for step in in_progress:
            lines.append(f"进行中：{step.id} {step.objective}")
    ready = ready_steps(plan)
    if plan.status == "active" and ready:
        lines.append("可执行步骤：")
        for step in ready[:_PLAN_CARD_MAX_STEPS]:
            criteria = (
                f"（验收：{'；'.join(step.success_criteria)}）"
                if step.success_criteria
                else ""
            )
            lines.append(f"- {step.id}：{step.objective}{criteria}")
    return "\n".join(lines)


def render_plan_detail(plan: Plan, events: Sequence[PlanEvent] = ()) -> str:
    """渲染面向终端/排障的计划详情：步骤状态、观测证据与事件时间线。

    功能点（planning）：CLI 查看计划（会话内 ``/plan`` 与 ``--show-plan``）的统一
    渲染入口——只读、无副作用，把「每步验收标准（事前）+ 步骤观测（事后证据）+
    append-only 事件（产生顺序）」一次摊开，便于核对证据如何落库并与步骤关联。

    Args:
        plan: 计划（含步骤运行期状态与观测）。
        events: 计划生命周期事件（按时间升序；空表示不展示事件）。

    Returns:
        多行可读文本（不含末尾换行）。
    """
    lines = [render_summary(plan)]
    lines.append(f"目标：{plan.goal}")
    if plan.constraints:
        lines.append("约束：" + "；".join(plan.constraints))
    lines.append(f"步骤（{len(plan.steps)}）：")
    for index, step in enumerate(plan.steps, start=1):
        deps = ", ".join(step.depends_on) or "-"
        lines.append(
            f"  {index}. [{step.status}] {step.id}：{step.objective}"
            f"（依赖：{deps}，尝试：{step.attempts}）"
        )
        if step.success_criteria:
            lines.append("     验收：" + "；".join(step.success_criteria))
        if step.observations:
            lines.append("     观测：")
            lines.extend(f"       - {item}" for item in step.observations)
        if step.last_error:
            lines.append(f"     备注：{step.last_error}")
    lines.append(f"事件时间线（{len(events)}）：")
    if not events:
        lines.append("  （无事件记录）")
    for event in events:
        payload = json.dumps(
            event.payload, ensure_ascii=False, sort_keys=True, default=str
        )
        lines.append(
            f"  [{event.created_at}] v{event.version} {event.event_type} {payload}"
        )
    return "\n".join(lines)


# 计划进度卡拼进请求 system 前缀时的固定分隔头
PLAN_CONTEXT_HEADER = "\n\n[当前计划状态]\n"


def make_plan_context_transform(
    store: PlanStore,
    *,
    trace_id: str,
) -> ContextTransform:
    """构造 AgentLoop 的计划进度卡上下文变换钩子（计划进度卡）。

    功能点（planning）：每轮推理前读取当前会话的活跃计划并渲染进度卡，
    经 append_system_context 临时拼进请求视图的 system 前缀（不写对话历史）；
    内部异常由 loop 的变换链统一降级（告警并保留上一步视图）。

    Args:
        store: 计划存储。
        trace_id: 当前会话追踪 ID（取该 trace 下的活跃计划）。

    Returns:
        上下文变换钩子（同步 callable：messages, round_ctx -> 新消息列表）。
    """

    def transform(
        messages: Sequence[Message], _round_ctx: RoundContext
    ) -> list[Message]:
        card = render_card(store.find_active(trace_id=trace_id))
        return append_system_context(
            messages, card, header=PLAN_CONTEXT_HEADER
        )

    return transform


def make_plan_probe(
    store: PlanStore,
    *,
    trace_id: str | None = None,
) -> Callable[["TurnReport"], int | None]:
    """构造 ProgressGuard 的 plan_probe：计划游标 = 已完成步骤数。

    ProgressGuard 的「计划是否向前推进」维度据此判定：已完成步骤数上升
    即强进展（清零停滞计数），避免多步计划执行被误判为无进展死循环。
    """

    def probe(_report: "TurnReport") -> int | None:
        plan = store.find_active(trace_id=trace_id)
        if plan is None:
            return None
        return completed_count(plan)

    return probe


def make_finish_task_plan_gate(store: PlanStore) -> BusinessPrecheck:
    """构造 finish_task 的计划完成预检查（BusinessPrecheck 协议）。

    在 RBAC 之后、审批/确认之前执行（runtime 业务预检查时序）：
    - 当前会话没有 active 计划（未建计划 / 已完成 / 已取消）→ 放行 None；
    - 存在 active 且未完成的计划 → 抛 PLAN_NOT_COMPLETED，
      把未完成步骤列表回填给模型，引导继续推进或先 cancel_plan。
    """

    async def plan_gate(
        params: Mapping[str, Any],
        context: ExecutionContext,
    ) -> None:
        del params  # 预检查只依赖会话上下文，不关心 finish_task 参数
        plan = store.find_active(trace_id=context.trace_id)
        if plan is None:
            return None
        pending = [
            step.id
            for step in plan.steps
            if step.status not in ("completed", "skipped")
        ]
        raise ToolBusinessError(
            "PLAN_NOT_COMPLETED",
            (
                f"计划 {plan.plan_id} 尚未完成（剩余步骤: {', '.join(pending) or '-'}）；"
                "请继续推进步骤，或先 cancel_plan 终止计划后再结束任务"
            ),
            retry_scope="new_args",
        )

    return plan_gate


__all__ = [
    "PLAN_CONTEXT_HEADER",
    "completed_count",
    "make_finish_task_plan_gate",
    "make_plan_context_transform",
    "make_plan_probe",
    "plan_summary",
    "ready_step_ids",
    "ready_steps",
    "render_card",
    "render_plan_detail",
    "render_snapshot",
    "render_summary",
]
