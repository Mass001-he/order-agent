"""计划层（planning）：显式计划的数据契约、存储、状态推进与工具。

模块职责：
- contracts.py：Plan / PlanStep / StepSpec / PlanSnapshot / 计划工具入出参；
- store.py：PlanStore 协议 + 内存实现 + SQLite 实现（DAG 校验、版本乐观锁、
  状态迁移、修订预算、事件历史）；
- executor.py：确定性查询与装配辅助（ready_steps / render_snapshot /
  render_card / plan_probe / finish_task 计划完成闸门 / 每轮进度卡上下文钩子）；
- tools.py：七个计划工具 ToolDefinition（增删改查 + 流程控制）；handler 已实现
  （create_plan / replan 内部调拆解 LLM，其余为 Store 转接）；
- prompts.py：create_plan / replan 内部 LLM 拆解步骤用的提示词。

调用关系（从外到内）：
    main.py 装配 → toolchain.py 挂载工具 + finish_task precheck
    → AgentLoop 每轮经 hooks.context_transforms 注入计划进度卡（make_plan_context_transform）
    → LLM 调计划工具 → runtime 八道闸门/结果治理/审计 → handler TODO → PlanStore
"""

from .contracts import (
    DEFAULT_MAX_REVISIONS,
    CancelPlanInput,
    CreatePlanInput,
    CreatePlanOutput,
    DependencyChange,
    GetPlanInput,
    GetPlanOutput,
    ListPlansInput,
    ListPlansOutput,
    PatchPlanInput,
    Plan,
    PlanEvent,
    PlanSnapshot,
    PlanSnapshotOutput,
    PlanStatus,
    PlanStep,
    PlanSummary,
    ReplanInput,
    ReplaceStepSpec,
    SkipStepSpec,
    StepAction,
    StepSpec,
    StepStatus,
    UpdatePlanStepInput,
    utc_iso,
)
from .executor import (
    PLAN_CONTEXT_HEADER,
    completed_count,
    make_finish_task_plan_gate,
    make_plan_context_transform,
    make_plan_probe,
    plan_summary,
    ready_step_ids,
    ready_steps,
    render_card,
    render_plan_detail,
    render_snapshot,
    render_summary,
)
from .store import (
    InMemoryPlanStore,
    PlanStore,
    SqlitePlanStore,
)
from .prompts import (
    DECOMPOSE_SYSTEM_PROMPT,
    build_decompose_user_prompt,
    build_replan_user_prompt,
)
from .tools import (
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
    build_plan_tools,
)

__all__ = [
    "CANCEL_PLAN_TOOL",
    "CREATE_PLAN_TOOL",
    "DECOMPOSE_SYSTEM_PROMPT",
    "DEFAULT_MAX_REVISIONS",
    "GET_PLAN_TOOL",
    "LIST_PLANS_TOOL",
    "PATCH_PLAN_TOOL",
    "PLAN_ALREADY_ACTIVE",
    "PLAN_CONTEXT_HEADER",
    "PLAN_DECOMPOSE_FAILED",
    "PLAN_DECOMPOSE_INVALID",
    "PLAN_LLM_UNAVAILABLE",
    "PLAN_MAX_STEPS",
    "PLAN_OBSERVATION_MAX_CHARS",
    "PLAN_READ_PERMISSION",
    "PLAN_STORE_DEPENDENCY",
    "PLAN_WRITE_PERMISSION",
    "REPLAN_TOOL",
    "UPDATE_PLAN_STEP_TOOL",
    "CancelPlanInput",
    "CreatePlanInput",
    "CreatePlanOutput",
    "DependencyChange",
    "GetPlanInput",
    "GetPlanOutput",
    "InMemoryPlanStore",
    "ListPlansInput",
    "ListPlansOutput",
    "PatchPlanInput",
    "Plan",
    "PlanEvent",
    "PlanSnapshot",
    "PlanSnapshotOutput",
    "PlanStatus",
    "PlanStep",
    "PlanStore",
    "PlanSummary",
    "ReplanInput",
    "ReplaceStepSpec",
    "SkipStepSpec",
    "SqlitePlanStore",
    "StepAction",
    "StepSpec",
    "StepStatus",
    "UpdatePlanStepInput",
    "build_decompose_user_prompt",
    "build_plan_tools",
    "build_replan_user_prompt",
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
    "utc_iso",
]
