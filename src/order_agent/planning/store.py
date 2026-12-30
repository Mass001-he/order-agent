"""计划存储：PlanStore 协议 + 内存实现（测试用）+ SQLite 实现（开发用）。

分层（与 approvals/store.py 同构）：

1. **纯状态迁移函数**（``build_new_plan`` / ``apply_*``）：只校验与改写传入的
   Plan 副本，违反不变量时抛 :class:`ToolBusinessError`（模型可读、可改参）；
   内存版与 SQLite 版**共用同一套规则**，保证两个实现语义完全一致；
2. **PlanStore 协议**：create / get / list / find_active / 事件查询 /
   步骤状态迁移 / patch / replan / cancel；
3. **InMemoryPlanStore**（单测用）与 **SqlitePlanStore**（落盘 var/plans.db，
   标准库 sqlite3 + schema.sql 幂等建表，事务内整体替换计划行与步骤行）。

强制不变量（任一违反即抛 ToolBusinessError，不落库）：

1. steps 非空、step id 唯一、depends_on 引用存在、依赖图无环（DAG）；
2. patch / replan 必带 expected_version 乐观并发：版本不匹配 PLAN_VERSION_CONFLICT；
3. 修订预算：revision_count < max_revisions，超限 PLAN_MAX_REVISIONS_EXCEEDED；
4. 只有 in_progress 的步骤才能 complete，且必须带非空 observation；
5. 依赖全部 completed 的 pending 步骤才可 start（skipped/failed/blocked 不满足依赖）；
6. skip 前必须先把下游依赖改接走，否则 PLAN_SKIP_REQUIRES_REWIRE；
7. 全部步骤 completed/skipped 且至少一个 completed → 计划自动收口为 completed。

约束：本模块不做 LLM 调用、不做结果治理（那是 planning/tools.py 与 runtime 的职责）。
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from ..runtime.contracts import ToolBusinessError
from .contracts import (
    DEFAULT_MAX_REVISIONS,
    PatchPlanInput,
    Plan,
    PlanEvent,
    PlanStatus,
    PlanStep,
    StepSpec,
    utc_iso,
)

_SCHEMA_PATH = Path(__file__).with_name("schema.sql")

_PLAN_COLUMNS = (
    "plan_id, trace_id, user_id, tenant_id, goal, constraints_json, status, "
    "version, revision_count, max_revisions, created_at, updated_at"
)


def _error(
    code: str,
    message: str,
    *,
    retry_scope: str = "never",
) -> ToolBusinessError:
    """构造计划业务错误（统一错误码 + 可读描述 + 重试作用域）。"""
    return ToolBusinessError(code, message, retry_scope=retry_scope)  # type: ignore[arg-type]


def _new_event(
    plan: Plan,
    event_type: str,
    payload: dict[str, Any] | None = None,
    *,
    now: str,
) -> PlanEvent:
    """构造一条计划事件（version 取事件发生时的计划版本）。"""
    return PlanEvent(
        event_id=uuid.uuid4().hex,
        plan_id=plan.plan_id,
        version=plan.version,
        event_type=event_type,
        payload=dict(payload or {}),
        created_at=now,
    )


# ---------------------------------------------------------------- 纯状态迁移


def _step_from_spec(spec: StepSpec) -> PlanStep:
    """StepSpec -> PlanStep（状态统一初始化为 pending，模型无法预置状态）。"""
    return PlanStep(
        id=spec.id,
        objective=spec.objective,
        depends_on=list(spec.depends_on),
        success_criteria=list(spec.success_criteria),
    )


def _validate_graph(steps: Sequence[PlanStep]) -> None:
    """校验依赖图不变量：非空 / id 唯一 / 依赖存在 / 无环。

    关键点：这里不信任任何调用方（create 的 LLM 拆解结果、patch 的局部修改、
    replan 的新步骤都要过这一关），全部校验通过才允许入库。
    """
    if not steps:
        raise _error(
            "PLAN_REQUIRES_STEPS", "计划至少需要一个步骤", retry_scope="new_args"
        )
    ids: set[str] = set()
    for step in steps:
        if step.id in ids:
            raise _error(
                "PLAN_DUPLICATE_STEP",
                f"步骤 id 重复: {step.id}",
                retry_scope="new_args",
            )
        ids.add(step.id)
    for step in steps:
        _check_dependencies_exist(step, ids)
    if _has_cycle(steps):
        raise _error(
            "PLAN_DEPENDENCY_CYCLE", "步骤依赖图存在环", retry_scope="new_args"
        )


def _check_dependencies_exist(step: PlanStep, ids: set[str]) -> None:
    """依赖必须指向已声明的步骤；禁止自依赖（自环）。"""
    for dep in step.depends_on:
        if dep == step.id:
            raise _error(
                "PLAN_DEPENDENCY_CYCLE",
                f"步骤不能依赖自身: {step.id}",
                retry_scope="new_args",
            )
        if dep not in ids:
            raise _error(
                "PLAN_UNKNOWN_DEPENDENCY",
                f"步骤 {step.id} 依赖不存在的步骤: {dep}",
                retry_scope="new_args",
            )


def _has_cycle(steps: Sequence[PlanStep]) -> bool:
    """三色 DFS 判环（visiting=当前路径，done=已确认无环）。"""
    by_id = {step.id: step for step in steps}
    visiting: set[str] = set()
    done: set[str] = set()

    def visit(step_id: str) -> bool:
        if step_id in done:
            return False
        if step_id in visiting:
            return True
        visiting.add(step_id)
        for dep in by_id[step_id].depends_on:
            if visit(dep):
                return True
        visiting.discard(step_id)
        done.add(step_id)
        return False

    return any(visit(step.id) for step in steps)


def _assert_active(plan: Plan) -> None:
    """只有 active 计划允许状态迁移/修订；完成/取消后一律拒绝。"""
    if plan.status != "active":
        raise _error(
            "PLAN_NOT_ACTIVE",
            f"计划 {plan.plan_id} 状态为 {plan.status}，不能再修改或推进",
        )


def _assert_version(plan: Plan, expected_version: int | None) -> None:
    """乐观并发校验：调用方基于旧版本发起的修订会被拒绝。"""
    if expected_version is None:
        return
    if expected_version != plan.version:
        raise _error(
            "PLAN_VERSION_CONFLICT",
            f"计划版本冲突：期望 v{expected_version}，当前 v{plan.version}（请先 get_plan 读最新版本）",
            retry_scope="new_args",
        )


def _require_step(plan: Plan, step_id: str) -> PlanStep:
    """按 id 取步骤；不存在抛 PLAN_UNKNOWN_STEP。"""
    for step in plan.steps:
        if step.id == step_id:
            return step
    raise _error(
        "PLAN_UNKNOWN_STEP",
        f"计划 {plan.plan_id} 中不存在步骤: {step_id}",
        retry_scope="new_args",
    )


def _deps_completed(plan: Plan, step: PlanStep) -> bool:
    """步骤是否就绪：自身依赖全部处于 completed（skipped 等都不满足）。"""
    status_by_id = {item.id: item.status for item in plan.steps}
    return all(status_by_id.get(dep) == "completed" for dep in step.depends_on)


def _maybe_complete(plan: Plan) -> bool:
    """收口校验：所有步骤 completed/skipped 且至少一个 completed → 计划 completed。

    关键点：这是「所有必要步骤跑完 + 目标校验通过 → plan completed」的
    确定性落点——模型只提交步骤完成申请，计划是否收口由这里判定，
    模型无法自己把计划标成 completed。
    """
    if plan.status != "active":
        return False
    if any(step.status not in ("completed", "skipped") for step in plan.steps):
        return False
    if not any(step.status == "completed" for step in plan.steps):
        return False
    plan.status = "completed"
    return True


def build_new_plan(
    *,
    goal: str,
    constraints: Sequence[str],
    steps: Sequence[StepSpec],
    max_revisions: int = DEFAULT_MAX_REVISIONS,
    trace_id: str = "",
    user_id: str = "",
    tenant_id: str = "",
    now: str | None = None,
) -> tuple[Plan, PlanEvent]:
    """校验并构造一份新计划（version=1、全部步骤 pending）。

    Raises:
        ToolBusinessError: goal 为空、步骤为空/重复/依赖缺失/有环、修订预算非法。
    """
    goal_text = goal.strip()
    if not goal_text:
        raise _error("PLAN_REQUIRES_GOAL", "计划必须有非空 goal", retry_scope="new_args")
    if max_revisions < 0:
        raise _error(
            "PLAN_INVALID_MAX_REVISIONS",
            f"max_revisions 必须 >= 0，当前 {max_revisions}",
            retry_scope="new_args",
        )
    plan_steps = [_step_from_spec(spec) for spec in steps]
    _validate_graph(plan_steps)
    timestamp = now or utc_iso()
    plan = Plan(
        plan_id=f"plan-{uuid.uuid4().hex[:12]}",
        trace_id=trace_id,
        user_id=user_id,
        tenant_id=tenant_id,
        goal=goal_text,
        constraints=[item.strip() for item in constraints if item.strip()],
        status="active",
        version=1,
        steps=plan_steps,
        revision_count=0,
        max_revisions=max_revisions,
        created_at=timestamp,
        updated_at=timestamp,
    )
    return plan, _new_event(
        plan, "created", {"goal": goal_text, "step_count": len(plan_steps)}, now=timestamp
    )


def apply_start(
    plan: Plan,
    step_id: str,
    expected_version: int | None,
    *,
    now: str,
) -> tuple[Plan, list[PlanEvent]]:
    """步骤开始：pending → in_progress（依赖必须全部 completed）。"""
    _assert_active(plan)
    _assert_version(plan, expected_version)
    candidate = plan.model_copy(deep=True)
    step = _require_step(candidate, step_id)
    if step.status == "in_progress":
        # 幂等：已在执行中不重复计 attempts、不重复记事件
        return candidate, []
    if step.status != "pending":
        raise _error(
            "PLAN_STEP_INVALID_TRANSITION",
            f"步骤 {step_id} 当前状态为 {step.status}，不能开始",
            retry_scope="new_args",
        )
    if not _deps_completed(candidate, step):
        missing = [
            dep
            for dep in step.depends_on
            if not any(
                item.id == dep and item.status == "completed"
                for item in candidate.steps
            )
        ]
        raise _error(
            "PLAN_STEP_NOT_READY",
            f"步骤 {step_id} 依赖未完成: {', '.join(missing) or '-'}",
            retry_scope="new_args",
        )
    step.status = "in_progress"
    step.attempts += 1
    candidate.updated_at = now
    return candidate, [
        _new_event(candidate, "step_started", {"step_id": step_id}, now=now)
    ]


def apply_complete(
    plan: Plan,
    step_id: str,
    observation: str,
    expected_version: int | None,
    *,
    now: str,
) -> tuple[Plan, list[PlanEvent]]:
    """步骤完成申请：只有 in_progress 可完成，且必须带非空观测。"""
    _assert_active(plan)
    _assert_version(plan, expected_version)
    observation_text = (observation or "").strip()
    candidate = plan.model_copy(deep=True)
    step = _require_step(candidate, step_id)
    if step.status != "in_progress":
        raise _error(
            "PLAN_STEP_NOT_RUNNING",
            f"步骤 {step_id} 当前状态为 {step.status}，只有进行中的步骤才能完成",
            retry_scope="new_args",
        )
    if not observation_text:
        raise _error(
            "PLAN_COMPLETION_REQUIRES_OBSERVATION",
            f"步骤 {step_id} 完成必须携带 observation（本轮工具实际观测摘要）",
            retry_scope="new_args",
        )
    step.observations.append(observation_text)
    step.status = "completed"
    candidate.updated_at = now
    events = [
        _new_event(
            candidate,
            "step_completed",
            {"step_id": step_id, "observation": observation_text},
            now=now,
        )
    ]
    # 关键点：完成最后一步时自动做收口校验（全部 completed/skipped → plan completed）
    if _maybe_complete(candidate):
        events.append(
            _new_event(
                candidate,
                "plan_completed",
                {
                    "completed_steps": sum(
                        1 for item in candidate.steps if item.status == "completed"
                    ),
                    "total_steps": len(candidate.steps),
                },
                now=now,
            )
        )
    return candidate, events


def apply_fail(
    plan: Plan,
    step_id: str,
    error: str,
    expected_version: int | None,
    *,
    now: str,
) -> tuple[Plan, list[PlanEvent]]:
    """步骤失败：记录失败原因，等待 patch/replan 或重试。"""
    _assert_active(plan)
    _assert_version(plan, expected_version)
    candidate = plan.model_copy(deep=True)
    step = _require_step(candidate, step_id)
    if step.status in ("completed", "skipped"):
        raise _error(
            "PLAN_STEP_INVALID_TRANSITION",
            f"步骤 {step_id} 当前状态为 {step.status}，不能标记失败",
            retry_scope="new_args",
        )
    reason = (error or "").strip() or "未提供失败原因"
    step.status = "failed"
    step.last_error = reason
    candidate.updated_at = now
    return candidate, [
        _new_event(
            candidate, "step_failed", {"step_id": step_id, "error": reason}, now=now
        )
    ]


def apply_block(
    plan: Plan,
    step_id: str,
    reason: str,
    expected_version: int | None,
    *,
    now: str,
) -> tuple[Plan, list[PlanEvent]]:
    """步骤阻塞：权限/预算/外部条件不满足时的显式挂起。"""
    _assert_active(plan)
    _assert_version(plan, expected_version)
    candidate = plan.model_copy(deep=True)
    step = _require_step(candidate, step_id)
    if step.status in ("completed", "skipped"):
        raise _error(
            "PLAN_STEP_INVALID_TRANSITION",
            f"步骤 {step_id} 当前状态为 {step.status}，不能标记阻塞",
            retry_scope="new_args",
        )
    reason_text = (reason or "").strip() or "未提供阻塞原因"
    step.status = "blocked"
    step.last_error = reason_text
    candidate.updated_at = now
    return candidate, [
        _new_event(
            candidate,
            "step_blocked",
            {"step_id": step_id, "reason": reason_text},
            now=now,
        )
    ]


def apply_patch(
    plan: Plan,
    request: PatchPlanInput,
    *,
    now: str,
) -> tuple[Plan, list[PlanEvent]]:
    """局部修订：在深拷贝上施工，全部校验通过才一次性提交（原子性）。

    支持 replace_step（旧步骤 skipped + 下游依赖自动改接）/ add_steps /
    set_dependencies / skip_step 任意组合；任何一步失败抛错，原计划保持不变。
    """
    _assert_active(plan)
    _assert_version(plan, request.expected_version)
    # 修订预算：到顶后只能继续执行，不能再改计划
    if plan.revision_count >= plan.max_revisions:
        raise _error(
            "PLAN_MAX_REVISIONS_EXCEEDED",
            f"计划 {plan.plan_id} 修订次数已达上限 {plan.max_revisions}",
        )
    reason = request.reason.strip()
    if not reason:
        raise _error(
            "PLAN_REVISION_REQUIRES_REASON", "修订计划必须提供 reason", retry_scope="new_args"
        )
    if not (
        request.replace_step is not None
        or request.add_steps
        or request.set_dependencies
        or request.skip_step is not None
    ):
        raise _error(
            "PLAN_PATCH_REQUIRES_CHANGE",
            "patch_plan 至少需要一项变更（replace_step / add_steps / set_dependencies / skip_step）",
            retry_scope="new_args",
        )

    # 在深拷贝上施工：改坏了不会影响原计划（原子提交的关键）
    candidate = plan.model_copy(deep=True)
    changes: list[str] = []

    if request.replace_step is not None:
        old_id = request.replace_step.old_step_id
        new_spec = request.replace_step.new_step
        index = next(
            (i for i, step in enumerate(candidate.steps) if step.id == old_id), None
        )
        if index is None:
            raise _error(
                "PLAN_UNKNOWN_STEP",
                f"计划 {plan.plan_id} 中不存在步骤: {old_id}",
                retry_scope="new_args",
            )
        if new_spec.id != old_id and any(
            step.id == new_spec.id for step in candidate.steps
        ):
            raise _error(
                "PLAN_DUPLICATE_STEP",
                f"替换后的步骤 id 已存在: {new_spec.id}",
                retry_scope="new_args",
            )
        old_step = candidate.steps[index]
        old_step.status = "skipped"
        old_step.last_error = f"replaced by {new_spec.id}"
        candidate.steps.insert(index + 1, _step_from_spec(new_spec))
        changes.append(f"replace:{old_id}->{new_spec.id}")
        # 下游依赖原子改接到新步骤（否则下游会一直等待已 skipped 的旧步骤）
        for step in candidate.steps:
            if old_id in step.depends_on:
                step.depends_on = [
                    new_spec.id if dep == old_id else dep for dep in step.depends_on
                ]
                changes.append(f"rewire:{step.id}->{new_spec.id}")

    for spec in request.add_steps:
        if any(step.id == spec.id for step in candidate.steps):
            raise _error(
                "PLAN_DUPLICATE_STEP",
                f"追加的步骤 id 已存在: {spec.id}",
                retry_scope="new_args",
            )
        candidate.steps.append(_step_from_spec(spec))
        changes.append(f"add:{spec.id}")

    for change in request.set_dependencies:
        step = _require_step(candidate, change.step_id)
        # 去重后整体替换（不做增量合并，避免残留旧边）
        step.depends_on = list(dict.fromkeys(change.depends_on))
        changes.append(f"depends:{step.id}->[{','.join(step.depends_on)}]")

    if request.skip_step is not None:
        skip_id = request.skip_step.step_id
        skip_reason = request.skip_step.reason.strip() or "未提供跳过原因"
        step = _require_step(candidate, skip_id)
        dependents = [
            item.id
            for item in candidate.steps
            if item.id != skip_id and skip_id in item.depends_on
        ]
        if dependents:
            raise _error(
                "PLAN_SKIP_REQUIRES_REWIRE",
                f"步骤 {skip_id} 仍被 {', '.join(dependents)} 依赖，请先改接依赖再跳过",
                retry_scope="new_args",
            )
        step.status = "skipped"
        step.last_error = f"skipped: {skip_reason}"
        changes.append(f"skip:{skip_id}")

    # 候选计划整体校验通过后才允许提交
    _validate_graph(candidate.steps)
    candidate.version += 1
    candidate.revision_count += 1
    candidate.updated_at = now
    return candidate, [
        _new_event(
            candidate, "patched", {"reason": reason, "changes": changes}, now=now
        )
    ]


def ensure_replan_allowed(
    plan: Plan,
    *,
    reason: str,
    expected_version: int,
) -> str:
    """校验 replan 的前置条件（只读、不落库）；返回归一化后的 reason。

    功能点（planning）：handler 在调用拆解 LLM 之前先用它预检，避免为
    必然被 Store 拒绝的请求白花一次模型调用；apply_replan 锁内仍会再
    校验一次（最终权威），两处共用同一套错误码与文案。

    Raises:
        ToolBusinessError: 计划非 active / 版本冲突 / 修订预算耗尽 / reason 为空。
    """
    _assert_active(plan)
    _assert_version(plan, expected_version)
    if plan.revision_count >= plan.max_revisions:
        raise _error(
            "PLAN_MAX_REVISIONS_EXCEEDED",
            f"计划 {plan.plan_id} 修订次数已达上限 {plan.max_revisions}",
        )
    reason_text = reason.strip()
    if not reason_text:
        raise _error(
            "PLAN_REVISION_REQUIRES_REASON",
            "replan 必须提供 reason",
            retry_scope="new_args",
        )
    return reason_text


def apply_replan(
    plan: Plan,
    *,
    reason: str,
    expected_version: int,
    remaining_steps: Sequence[StepSpec],
    now: str,
) -> tuple[Plan, list[PlanEvent]]:
    """路线级重规划：保留已完成（及历史 skipped）步骤，用新步骤替换剩余路线。

    关键点：
    - 旧的未完成步骤从步骤表中移除（记录在事件 payload.replaced 里，历史可回放）；
    - 新步骤的 depends_on 只能指向「已完成步骤」或「本次新增步骤」，
      不允许依赖被替换掉的旧步骤（否则永远无法就绪）。
    """
    # 功能点（planning）：前置校验抽出为 ensure_replan_allowed，handler 预检复用同一口径
    reason_text = ensure_replan_allowed(
        plan, reason=reason, expected_version=expected_version
    )
    if not remaining_steps:
        raise _error(
            "PLAN_REQUIRES_REMAINING_STEPS",
            "replan 至少需要一个新的剩余步骤",
            retry_scope="new_args",
        )

    candidate = plan.model_copy(deep=True)
    removed = [
        step.id
        for step in candidate.steps
        if step.status not in ("completed", "skipped")
    ]
    kept = [
        step for step in candidate.steps if step.status in ("completed", "skipped")
    ]
    completed_ids = {
        step.id for step in kept if step.status == "completed"
    }
    kept_ids = {step.id for step in kept}

    new_ids: set[str] = set()
    for spec in remaining_steps:
        if spec.id in kept_ids or spec.id in new_ids:
            raise _error(
                "PLAN_DUPLICATE_STEP",
                f"replan 步骤 id 重复或与保留步骤冲突: {spec.id}",
                retry_scope="new_args",
            )
        new_ids.add(spec.id)

    allowed_deps = completed_ids | new_ids
    for spec in remaining_steps:
        for dep in spec.depends_on:
            if dep not in allowed_deps:
                raise _error(
                    "PLAN_UNKNOWN_DEPENDENCY",
                    f"replan 步骤 {spec.id} 依赖不可用步骤: {dep}（只能依赖已完成步骤或新步骤）",
                    retry_scope="new_args",
                )

    candidate.steps = kept + [_step_from_spec(spec) for spec in remaining_steps]
    _validate_graph(candidate.steps)
    candidate.version += 1
    candidate.revision_count += 1
    candidate.updated_at = now
    return candidate, [
        _new_event(
            candidate,
            "replanned",
            {
                "reason": reason_text,
                "replaced": removed,
                "added": [spec.id for spec in remaining_steps],
            },
            now=now,
        )
    ]


def apply_cancel(
    plan: Plan, reason: str, *, now: str
) -> tuple[Plan, list[PlanEvent]]:
    """终止计划（保留记录，不物理删除）；已取消按幂等处理。"""
    reason_text = reason.strip()
    if not reason_text:
        raise _error(
            "PLAN_CANCEL_REQUIRES_REASON",
            "cancel_plan 必须提供 reason",
            retry_scope="new_args",
        )
    if plan.status == "cancelled":
        return plan.model_copy(deep=True), []
    if plan.status == "completed":
        raise _error(
            "PLAN_NOT_ACTIVE", f"计划 {plan.plan_id} 已完成，不能取消"
        )
    candidate = plan.model_copy(deep=True)
    candidate.status = "cancelled"
    candidate.updated_at = now
    return candidate, [
        _new_event(candidate, "cancelled", {"reason": reason_text}, now=now)
    ]


# ---------------------------------------------------------------- 存储协议


@runtime_checkable
class PlanStore(Protocol):
    """计划存储协议（同步接口，内存实现与 SQLite 实现均满足）。"""

    def create_plan(
        self,
        *,
        goal: str,
        constraints: Sequence[str] = (),
        steps: Sequence[StepSpec],
        max_revisions: int = DEFAULT_MAX_REVISIONS,
        trace_id: str = "",
        user_id: str = "",
        tenant_id: str = "",
    ) -> Plan:
        """创建并入库一份新计划（校验不通过抛 ToolBusinessError）。"""
        ...

    def get_plan(self, plan_id: str) -> Plan | None:
        """按主键取计划（副本）；不存在返回 None。"""
        ...

    def list_plans(
        self,
        *,
        status: PlanStatus | None = None,
        limit: int = 20,
        trace_id: str | None = None,
    ) -> list[Plan]:
        """列出计划（按 updated_at/created_at 倒序）。"""
        ...

    def find_active(self, *, trace_id: str | None = None) -> Plan | None:
        """取当前最新的 active 计划（可按 trace_id 限定会话）。"""
        ...

    def list_events(self, plan_id: str) -> list[PlanEvent]:
        """列出计划的全部生命周期事件（append-only 历史）。"""
        ...

    def start_step(
        self, plan_id: str, step_id: str, expected_version: int | None = None
    ) -> Plan:
        """步骤开始（pending → in_progress，依赖必须全部 completed）。"""
        ...

    def complete_step(
        self,
        plan_id: str,
        step_id: str,
        observation: str,
        expected_version: int | None = None,
    ) -> Plan:
        """步骤完成（仅 in_progress 可完成，必须带非空 observation）。"""
        ...

    def fail_step(
        self,
        plan_id: str,
        step_id: str,
        error: str,
        expected_version: int | None = None,
    ) -> Plan:
        """步骤失败。"""
        ...

    def block_step(
        self,
        plan_id: str,
        step_id: str,
        reason: str,
        expected_version: int | None = None,
    ) -> Plan:
        """步骤阻塞。"""
        ...

    def patch_plan(self, plan_id: str, request: PatchPlanInput) -> Plan:
        """局部修订（带版本乐观并发与修订预算）。"""
        ...

    def replan(
        self,
        plan_id: str,
        *,
        reason: str,
        expected_version: int,
        remaining_steps: Sequence[StepSpec],
    ) -> Plan:
        """路线级重规划（保留已完成步骤）。"""
        ...

    def cancel_plan(self, plan_id: str, reason: str) -> Plan:
        """终止计划。"""
        ...

    def close(self) -> None:
        """释放底层资源（内存实现为空操作）。"""
        ...


# ---------------------------------------------------------------- 公共骨架


class _PlanStoreBase:
    """公共读写骨架：锁 + 状态迁移调度；底层 IO 由子类实现。

    关键点：所有写路径都在 ``self._lock`` 内完成「读当前计划 → 纯函数迁移 →
    写回 + 追加事件」，避免并发下基于过期状态提交（与 SQLite 事务配合）。
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()

    # ---- 子类实现 ----
    def _load(self, plan_id: str) -> Plan | None:
        raise NotImplementedError

    def _save(self, plan: Plan) -> None:
        raise NotImplementedError

    def _append_event(self, event: PlanEvent) -> None:
        raise NotImplementedError

    def _query_plans(
        self,
        *,
        status: PlanStatus | None,
        limit: int,
        trace_id: str | None,
    ) -> list[Plan]:
        raise NotImplementedError

    def _query_events(self, plan_id: str) -> list[PlanEvent]:
        raise NotImplementedError

    # ---- 公共 API ----
    def create_plan(
        self,
        *,
        goal: str,
        constraints: Sequence[str] = (),
        steps: Sequence[StepSpec],
        max_revisions: int = DEFAULT_MAX_REVISIONS,
        trace_id: str = "",
        user_id: str = "",
        tenant_id: str = "",
    ) -> Plan:
        """校验并入库新计划（步骤校验 + DAG 校验不通过不落库）。"""
        plan, event = build_new_plan(
            goal=goal,
            constraints=constraints,
            steps=steps,
            max_revisions=max_revisions,
            trace_id=trace_id,
            user_id=user_id,
            tenant_id=tenant_id,
        )
        with self._lock:
            self._save(plan)
            self._append_event(event)
        return plan.model_copy(deep=True)

    def get_plan(self, plan_id: str) -> Plan | None:
        with self._lock:
            return self._load(plan_id)

    def list_plans(
        self,
        *,
        status: PlanStatus | None = None,
        limit: int = 20,
        trace_id: str | None = None,
    ) -> list[Plan]:
        with self._lock:
            return self._query_plans(status=status, limit=limit, trace_id=trace_id)

    def find_active(self, *, trace_id: str | None = None) -> Plan | None:
        """取当前活跃计划（按 updated_at/created_at 最新）。"""
        plans = self.list_plans(status="active", limit=1, trace_id=trace_id)
        return plans[0] if plans else None

    def list_events(self, plan_id: str) -> list[PlanEvent]:
        with self._lock:
            return self._query_events(plan_id)

    def _load_required(self, plan_id: str) -> Plan:
        plan = self._load(plan_id)
        if plan is None:
            raise _error("PLAN_NOT_FOUND", f"计划不存在: {plan_id}")
        return plan

    def _commit(self, plan: Plan, events: Sequence[PlanEvent]) -> Plan:
        """提交迁移结果：先写计划，再追加事件（同一把锁内）。"""
        self._save(plan)
        for event in events:
            self._append_event(event)
        return plan.model_copy(deep=True)

    def start_step(
        self, plan_id: str, step_id: str, expected_version: int | None = None
    ) -> Plan:
        with self._lock:
            plan = self._load_required(plan_id)
            candidate, events = apply_start(
                plan, step_id, expected_version, now=utc_iso()
            )
            return self._commit(candidate, events)

    def complete_step(
        self,
        plan_id: str,
        step_id: str,
        observation: str,
        expected_version: int | None = None,
    ) -> Plan:
        with self._lock:
            plan = self._load_required(plan_id)
            candidate, events = apply_complete(
                plan, step_id, observation, expected_version, now=utc_iso()
            )
            return self._commit(candidate, events)

    def fail_step(
        self,
        plan_id: str,
        step_id: str,
        error: str,
        expected_version: int | None = None,
    ) -> Plan:
        with self._lock:
            plan = self._load_required(plan_id)
            candidate, events = apply_fail(
                plan, step_id, error, expected_version, now=utc_iso()
            )
            return self._commit(candidate, events)

    def block_step(
        self,
        plan_id: str,
        step_id: str,
        reason: str,
        expected_version: int | None = None,
    ) -> Plan:
        with self._lock:
            plan = self._load_required(plan_id)
            candidate, events = apply_block(
                plan, step_id, reason, expected_version, now=utc_iso()
            )
            return self._commit(candidate, events)

    def patch_plan(self, plan_id: str, request: PatchPlanInput) -> Plan:
        with self._lock:
            plan = self._load_required(plan_id)
            candidate, events = apply_patch(plan, request, now=utc_iso())
            return self._commit(candidate, events)

    def replan(
        self,
        plan_id: str,
        *,
        reason: str,
        expected_version: int,
        remaining_steps: Sequence[StepSpec],
    ) -> Plan:
        with self._lock:
            plan = self._load_required(plan_id)
            candidate, events = apply_replan(
                plan,
                reason=reason,
                expected_version=expected_version,
                remaining_steps=remaining_steps,
                now=utc_iso(),
            )
            return self._commit(candidate, events)

    def cancel_plan(self, plan_id: str, reason: str) -> Plan:
        with self._lock:
            plan = self._load_required(plan_id)
            candidate, events = apply_cancel(plan, reason, now=utc_iso())
            return self._commit(candidate, events)

    def close(self) -> None:
        """默认无资源需要释放。"""
        return None


# ---------------------------------------------------------------- 内存实现


class InMemoryPlanStore(_PlanStoreBase):
    """内存实现的计划存储（单测用，语义与 SQLite 版一致）。"""

    def __init__(self) -> None:
        super().__init__()
        self._plans: dict[str, Plan] = {}
        self._events: dict[str, list[PlanEvent]] = {}

    def _load(self, plan_id: str) -> Plan | None:
        plan = self._plans.get(plan_id)
        return plan.model_copy(deep=True) if plan is not None else None

    def _save(self, plan: Plan) -> None:
        # 存副本：调用方后续修改返回值不会污染存储
        self._plans[plan.plan_id] = plan.model_copy(deep=True)

    def _append_event(self, event: PlanEvent) -> None:
        self._events.setdefault(event.plan_id, []).append(event.model_copy(deep=True))

    def _query_plans(
        self,
        *,
        status: PlanStatus | None,
        limit: int,
        trace_id: str | None,
    ) -> list[Plan]:
        items = [
            plan
            for plan in self._plans.values()
            if (status is None or plan.status == status)
            and (trace_id is None or plan.trace_id == trace_id)
        ]
        items.sort(
            key=lambda plan: (plan.updated_at, plan.created_at, plan.plan_id),
            reverse=True,
        )
        return [plan.model_copy(deep=True) for plan in items[: max(limit, 0)]]

    def _query_events(self, plan_id: str) -> list[PlanEvent]:
        return [
            event.model_copy(deep=True) for event in self._events.get(plan_id, [])
        ]


# ---------------------------------------------------------------- SQLite 实现


class SqlitePlanStore(_PlanStoreBase):
    """SQLite 实现的计划存储（开发/教学用；生产建议 PostgreSQL）。

    写路径：``_save`` 在单个事务内 UPSERT plans 行 + 整体重建 plan_steps 行，
    ``_append_event`` 追加 plan_events；两者由基类在同一把锁内顺序调用。
    """

    def __init__(self, db_path: str | Path) -> None:
        """打开（必要时创建）计划库并初始化表结构。

        Args:
            db_path: 数据库文件路径；":memory:" 为内存库（测试用）。
        """
        super().__init__()
        self._path = str(db_path)
        if self._path != ":memory:":
            Path(self._path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            if self._path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA busy_timeout=5000")
            # 外键约束：plan_steps / plan_events 依赖 plans 存在
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(_SCHEMA_PATH.read_text(encoding="utf-8"))
            self._conn.commit()

    def close(self) -> None:
        """关闭数据库连接。"""
        with self._lock:
            self._conn.close()

    def _load(self, plan_id: str) -> Plan | None:
        row = self._conn.execute(
            f"SELECT {_PLAN_COLUMNS} FROM plans WHERE plan_id = ?", (plan_id,)
        ).fetchone()
        if row is None:
            return None
        step_rows = self._conn.execute(
            "SELECT step_id, objective, depends_on_json, success_criteria_json, "
            "status, attempts, last_error, observations_json "
            "FROM plan_steps WHERE plan_id = ? ORDER BY seq ASC",
            (plan_id,),
        ).fetchall()
        steps = [
            PlanStep(
                id=step_row["step_id"],
                objective=step_row["objective"],
                depends_on=json.loads(step_row["depends_on_json"]),
                success_criteria=json.loads(step_row["success_criteria_json"]),
                status=step_row["status"],
                attempts=step_row["attempts"],
                last_error=step_row["last_error"],
                observations=json.loads(step_row["observations_json"]),
            )
            for step_row in step_rows
        ]
        return Plan(
            plan_id=row["plan_id"],
            trace_id=row["trace_id"],
            user_id=row["user_id"],
            tenant_id=row["tenant_id"],
            goal=row["goal"],
            constraints=json.loads(row["constraints_json"]),
            status=row["status"],
            version=row["version"],
            steps=steps,
            revision_count=row["revision_count"],
            max_revisions=row["max_revisions"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def _save(self, plan: Plan) -> None:
        # 单事务：UPSERT 主记录 + 整体重建步骤行（步骤列表小，简单可靠）
        with self._conn:
            self._conn.execute(
                f"INSERT INTO plans ({_PLAN_COLUMNS}) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(plan_id) DO UPDATE SET "
                "trace_id=excluded.trace_id, user_id=excluded.user_id, "
                "tenant_id=excluded.tenant_id, goal=excluded.goal, "
                "constraints_json=excluded.constraints_json, status=excluded.status, "
                "version=excluded.version, revision_count=excluded.revision_count, "
                "max_revisions=excluded.max_revisions, "
                "created_at=excluded.created_at, updated_at=excluded.updated_at",
                (
                    plan.plan_id,
                    plan.trace_id,
                    plan.user_id,
                    plan.tenant_id,
                    plan.goal,
                    json.dumps(plan.constraints, ensure_ascii=False),
                    plan.status,
                    plan.version,
                    plan.revision_count,
                    plan.max_revisions,
                    plan.created_at,
                    plan.updated_at,
                ),
            )
            self._conn.execute(
                "DELETE FROM plan_steps WHERE plan_id = ?", (plan.plan_id,)
            )
            self._conn.executemany(
                "INSERT INTO plan_steps (plan_id, step_id, seq, objective, "
                "depends_on_json, success_criteria_json, status, attempts, "
                "last_error, observations_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        plan.plan_id,
                        step.id,
                        index,
                        step.objective,
                        json.dumps(step.depends_on, ensure_ascii=False),
                        json.dumps(step.success_criteria, ensure_ascii=False),
                        step.status,
                        step.attempts,
                        step.last_error,
                        json.dumps(step.observations, ensure_ascii=False),
                    )
                    for index, step in enumerate(plan.steps)
                ],
            )

    def _append_event(self, event: PlanEvent) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT INTO plan_events (event_id, plan_id, version, event_type, "
                "payload_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    event.event_id,
                    event.plan_id,
                    event.version,
                    event.event_type,
                    json.dumps(
                        event.payload, ensure_ascii=False, sort_keys=True, default=str
                    ),
                    event.created_at,
                ),
            )

    def _query_plans(
        self,
        *,
        status: PlanStatus | None,
        limit: int,
        trace_id: str | None,
    ) -> list[Plan]:
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if trace_id is not None:
            clauses.append("trace_id = ?")
            params.append(trace_id)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        rows = self._conn.execute(
            f"SELECT plan_id FROM plans{where} "
            "ORDER BY updated_at DESC, created_at DESC, plan_id DESC LIMIT ?",
            (*params, max(limit, 0)),
        ).fetchall()
        plans: list[Plan] = []
        for row in rows:
            plan = self._load(row["plan_id"])
            if plan is not None:
                plans.append(plan)
        return plans

    def _query_events(self, plan_id: str) -> list[PlanEvent]:
        rows = self._conn.execute(
            "SELECT event_id, plan_id, version, event_type, payload_json, created_at "
            "FROM plan_events WHERE plan_id = ? ORDER BY created_at ASC, rowid ASC",
            (plan_id,),
        ).fetchall()
        return [
            PlanEvent(
                event_id=row["event_id"],
                plan_id=row["plan_id"],
                version=row["version"],
                event_type=row["event_type"],
                payload=json.loads(row["payload_json"]),
                created_at=row["created_at"],
            )
            for row in rows
        ]


__all__ = [
    "InMemoryPlanStore",
    "PlanStore",
    "SqlitePlanStore",
    "apply_block",
    "apply_cancel",
    "apply_complete",
    "apply_fail",
    "apply_patch",
    "apply_replan",
    "apply_start",
    "build_new_plan",
    "ensure_replan_allowed",
]
