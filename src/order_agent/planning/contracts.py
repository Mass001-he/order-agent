"""计划层数据契约：Plan / PlanStep / StepSpec / 快照与计划工具入出参。

本模块只回答"长什么样"，不含任何执行逻辑：

- StepSpec：模型唯一能"写"的计划形态（id / objective / depends_on /
  success_criteria），**没有** status / attempts / observations，
  所以模型无法在创建或修订时就把某一步标成 completed；
- PlanStep / Plan：运行期状态由 PlanStore 托管；
- PlanSnapshot：工具返回值与进度卡使用的只读视图（含就绪步骤与进度统计）；
- PlanEvent：计划生命周期事件（append-only 修订/状态迁移历史，供审计回放）；
- 七个计划工具的入参/出参模型（create_plan / get_plan / list_plans /
  update_plan_step / patch_plan / replan / cancel_plan）。

约束：全部继承 runtime.contracts.StrictModel（extra=forbid），
与项目其余数据契约口径一致（snake_case，不照搬参考实现的字段命名）。
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import Field

from ..runtime.contracts import StrictModel

# 计划生命周期状态：修订（patch/replan）不单独占状态，原子提交后仍为 active
PlanStatus = Literal["active", "completed", "cancelled"]

# 步骤状态：pending 等待依赖 → in_progress 执行中 → completed / failed / blocked；
# skipped 表示被替换或明确放弃（不满足下游依赖）
StepStatus = Literal[
    "pending",
    "in_progress",
    "completed",
    "blocked",
    "failed",
    "skipped",
]

# update_plan_step 支持的状态迁移动作
StepAction = Literal["start", "complete", "block", "fail"]

# 默认修订预算（单个计划允许的最大修订次数，patch_plan / replan 共用）
DEFAULT_MAX_REVISIONS = 2


def utc_iso(now: datetime | None = None) -> str:
    """把时间统一成固定宽度的 UTC ISO-8601 字符串。

    固定宽度保证 SQL 里可按字符串字典序排序与比较（与 audit/contracts.py 口径一致）。

    Args:
        now: 指定时间；None 时取当前 UTC 时间。

    Returns:
        微秒精度的 UTC ISO-8601 字符串。
    """
    target = now or datetime.now(timezone.utc)
    return target.astimezone(timezone.utc).isoformat(timespec="microseconds")


class StepSpec(StrictModel):
    """模型可见的步骤规格（只描述结果与依赖，状态由 PlanStore 托管）。

    Attributes:
        id: 机器标识（后续 update_plan_step / 依赖引用都用它）。
        objective: 完成后应产生的新事实，而不是"做个什么动作"。
        depends_on: 前置步骤 id 列表；为空表示可以立即开始。
        success_criteria: 事前定义的验收标准（提示模型该收集哪类观测）。
    """

    id: str = Field(min_length=1, description="步骤机器标识，如 step-1")
    objective: str = Field(min_length=1, description="步骤要产生的新事实（可验收结果）")
    depends_on: list[str] = Field(
        default_factory=list, description="前置步骤 id 列表（依赖图必须无环）"
    )
    success_criteria: list[str] = Field(
        default_factory=list, description="事前定义的完成/验收标准"
    )


class PlanStep(StrictModel):
    """运行期托管的计划步骤（StepSpec 字段 + 状态/观测/尝试次数）。"""

    id: str
    objective: str
    depends_on: list[str] = Field(default_factory=list)
    success_criteria: list[str] = Field(default_factory=list)
    status: StepStatus = "pending"
    attempts: int = 0
    last_error: str | None = None
    observations: list[str] = Field(default_factory=list)


class Plan(StrictModel):
    """一份显式计划（一次任务的目标 + 约束 + 步骤依赖图 + 修订状态）。

    Attributes:
        plan_id: 计划主键（plan-<12 位 hex>）。
        trace_id / user_id / tenant_id: 会话归属（按会话取活跃计划、finish_task 校验用）。
        goal: 总目标。
        constraints: 不可逾越的边界。
        status: active / completed / cancelled。
        version: 修订版本号（patch/replan 原子提交时 +1，用于乐观并发）。
        steps: 步骤列表（顺序即展示顺序，执行顺序由 depends_on 决定）。
        revision_count / max_revisions: 已用修订次数与修订预算。
        created_at / updated_at: UTC ISO-8601 时间戳。
    """

    plan_id: str
    trace_id: str = ""
    user_id: str = ""
    tenant_id: str = ""
    goal: str
    constraints: list[str] = Field(default_factory=list)
    status: PlanStatus = "active"
    version: int = 1
    steps: list[PlanStep]
    revision_count: int = 0
    max_revisions: int = DEFAULT_MAX_REVISIONS
    created_at: str = ""
    updated_at: str = ""


class PlanEvent(StrictModel):
    """计划生命周期事件（append-only，落 plan_events 表供审计回放）。

    Attributes:
        event_id: 事件主键（uuid4 hex）。
        plan_id: 所属计划。
        version: 事件发生时的计划版本号。
        event_type: created / step_started / step_completed / plan_completed /
            step_failed / step_blocked / patched / replanned / cancelled。
        payload: 结构化附加事实（reason / changes / step_id 等，禁止放敏感原文）。
        created_at: UTC ISO-8601 时间戳。
    """

    event_id: str
    plan_id: str
    version: int
    event_type: str
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: str = ""


class PlanSnapshot(StrictModel):
    """计划的模型可见快照（工具出参与进度卡的数据源）。

    Attributes:
        plan_id / goal / constraints / status / version: 计划核心字段。
        revision_count / max_revisions: 修订预算使用情况。
        steps: 完整步骤列表（含状态与观测）。
        ready_steps: 当前就绪（依赖全部 completed 且自身 pending）的步骤 id。
        completed_steps / total_steps: 进度统计（总步骤数含 skipped）。
    """

    plan_id: str
    goal: str
    constraints: list[str] = Field(default_factory=list)
    status: PlanStatus
    version: int
    revision_count: int
    max_revisions: int
    steps: list[PlanStep]
    ready_steps: list[str] = Field(default_factory=list)
    completed_steps: int = 0
    total_steps: int = 0


class PlanSummary(StrictModel):
    """计划列表项摘要（list_plans 出参，控制返回体积）。"""

    plan_id: str
    goal: str
    status: PlanStatus
    version: int
    completed_steps: int = 0
    total_steps: int = 0


# ------------------------------------------------------------ 计划工具入参/出参
# 七个工具（create_plan/get_plan/list_plans/update_plan_step/patch_plan/
# replan/cancel_plan）的契约；handler 具体功能留 TODO（见 planning/tools.py）。


class CreatePlanInput(StrictModel):
    """create_plan 入参：目标 + 约束，由工具内部 LLM 拆解步骤并入库。"""

    goal: str = Field(min_length=1, description="本次任务的总目标")
    constraints: list[str] = Field(
        default_factory=list, description="不可逾越的边界（如只读、只操作某租户）"
    )
    max_revisions: int | None = Field(
        default=None, ge=0, description="可选修订预算覆盖；缺省用系统默认"
    )


class CreatePlanOutput(StrictModel):
    """create_plan 出参：plan_id + 摘要 + 可执行步骤（快照）。"""

    ok: Literal[True] = True
    plan_id: str
    summary: str
    plan: PlanSnapshot


class GetPlanInput(StrictModel):
    """get_plan 入参：plan_id 缺省时取当前会话的活跃计划。"""

    plan_id: str | None = Field(default=None, description="计划 ID；缺省取当前活跃计划")


class GetPlanOutput(StrictModel):
    """get_plan 出参：计划快照（无计划时为 None）+ 修订/状态事件历史。"""

    ok: Literal[True] = True
    plan: PlanSnapshot | None = None
    events: list[PlanEvent] = Field(default_factory=list)


class ListPlansInput(StrictModel):
    """list_plans 入参：按状态过滤 + 条数上限。"""

    status: PlanStatus | None = Field(default=None, description="按计划状态过滤")
    limit: int = Field(default=20, ge=1, le=100, description="最多返回条数")


class ListPlansOutput(StrictModel):
    """list_plans 出参：计划摘要列表。"""

    ok: Literal[True] = True
    plans: list[PlanSummary] = Field(default_factory=list)


class UpdatePlanStepInput(StrictModel):
    """update_plan_step 入参：对单个步骤提案状态迁移。

    complete 必须带 observation（本轮实际观测）；block/fail 用 reason 说明原因。
    """

    plan_id: str = Field(min_length=1, description="计划 ID")
    step_id: str = Field(min_length=1, description="步骤 ID")
    action: StepAction = Field(description="start / complete / block / fail")
    observation: str | None = Field(
        default=None, description="action=complete 时必填：本轮工具实际观测摘要"
    )
    reason: str | None = Field(
        default=None, description="action=block/fail 时的原因说明"
    )
    expected_version: int | None = Field(
        default=None, ge=1, description="可选乐观并发版本号"
    )


class ReplaceStepSpec(StrictModel):
    """patch_plan 的替换步骤指令：旧步骤置 skipped，下游依赖原子改接到新步骤。"""

    old_step_id: str = Field(min_length=1, description="被替换的步骤 ID")
    new_step: StepSpec


class DependencyChange(StrictModel):
    """patch_plan 的依赖改接指令：整体替换该步骤的 depends_on。"""

    step_id: str = Field(min_length=1, description="要改依赖的步骤 ID")
    depends_on: list[str] = Field(default_factory=list, description="新的前置步骤 id 列表")


class SkipStepSpec(StrictModel):
    """patch_plan 的跳过指令：仍被下游依赖时必须先改接再跳过。"""

    step_id: str = Field(min_length=1, description="要跳过的步骤 ID")
    reason: str = Field(min_length=1, description="跳过原因")


class PatchPlanInput(StrictModel):
    """patch_plan 入参：结构化局部修订（replace/add/dependencies/skip 可组合）。

    必填 reason 与 expected_version：不允许无理由改计划，也不允许基于过期版本改。
    """

    plan_id: str = Field(min_length=1, description="计划 ID")
    reason: str = Field(min_length=1, description="修订理由（必填）")
    expected_version: int = Field(ge=1, description="基于哪一版本修订（乐观并发）")
    replace_step: ReplaceStepSpec | None = Field(
        default=None, description="替换某个步骤（下游依赖自动改接）"
    )
    add_steps: list[StepSpec] = Field(
        default_factory=list, description="追加的新步骤（全新 id）"
    )
    set_dependencies: list[DependencyChange] = Field(
        default_factory=list, description="改接步骤依赖"
    )
    skip_step: SkipStepSpec | None = Field(
        default=None, description="跳过某个步骤（有下游依赖时必须先改接）"
    )


class ReplanInput(StrictModel):
    """replan 入参：路线失效时重建剩余步骤（保留已完成步骤）。"""

    plan_id: str = Field(min_length=1, description="计划 ID")
    reason: str = Field(min_length=1, description="路线失效原因（必填）")
    expected_version: int = Field(ge=1, description="基于哪一版本重规划（乐观并发）")
    hint: str | None = Field(
        default=None, description="可选提示：给拆解 LLM 的新路线方向"
    )


class CancelPlanInput(StrictModel):
    """cancel_plan 入参：终止计划（保留记录，不物理删除）。"""

    plan_id: str = Field(min_length=1, description="计划 ID")
    reason: str = Field(min_length=1, description="取消原因（必填）")


class PlanSnapshotOutput(StrictModel):
    """update_plan_step / patch_plan / replan / cancel_plan 的统一出参。"""

    ok: Literal[True] = True
    plan: PlanSnapshot


__all__ = [
    "DEFAULT_MAX_REVISIONS",
    "CancelPlanInput",
    "CreatePlanInput",
    "CreatePlanOutput",
    "DependencyChange",
    "GetPlanInput",
    "GetPlanOutput",
    "ListPlansInput",
    "ListPlansOutput",
    "PatchPlanInput",
    "Plan",
    "PlanEvent",
    "PlanSnapshot",
    "PlanSnapshotOutput",
    "PlanStatus",
    "PlanStep",
    "PlanSummary",
    "ReplanInput",
    "ReplaceStepSpec",
    "SkipStepSpec",
    "StepAction",
    "StepSpec",
    "StepStatus",
    "UpdatePlanStepInput",
    "utc_iso",
]
