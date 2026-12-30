"""计划工具契约与 Handler（增删改查 + 流程控制）。

设计原则：
- 模型只能通过这七个 ToolDefinition 提案计划操作；
  handler 负责校验并委托 PlanStore，模型不能直接改运行期状态；
- 全部工具走现有治理链路：ToolDefinition → runtime 八道闸门 → 业务预检查 →
  ResultGovernor 结果治理 → 决策/执行双审计 → trace span；
- 读工具（get_plan / list_plans）：effect=read、risk=low、permission=plan:read；
- 写工具（create_plan / update_plan_step / patch_plan / replan / cancel_plan）：
  effect=idempotent_write（内部治理状态写入，带版本乐观锁/幂等语义，
  不触发人工审批；risk=low）、permission=plan:write；
- create_plan / replan 内部要调 LLM 拆解步骤：timeout_s=60、max_retries=0
  （禁止执行层重放，重试交给 llm/ 层网关），并通过闭包注入的 llm 使用共享配额；
- 所有工具都声明依赖 PLAN_STORE_DEPENDENCY（装配时随工具标记为健康）。

当前状态：全部 handler 已实现：
- 纯 Store 转接：get_plan / list_plans / update_plan_step / patch_plan / cancel_plan；
- 内部 LLM 拆解：create_plan / replan（拆解模型走注入的 LLMProvider，共享会话配额
  与网关重试/超时；handler 不再包第二层重试，失败分类映射为业务错误回执）。
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import ValidationError

from ..llm.contracts import LLMProvider, Message
from ..llm.errors import RETRYABLE_KINDS, LLMError
from ..runtime.contracts import ExecutionContext, ToolBusinessError
from ..runtime.policy import ToolPolicy
from ..runtime.registry import ToolDefinition
from .contracts import (
    DEFAULT_MAX_REVISIONS,
    CancelPlanInput,
    CreatePlanInput,
    CreatePlanOutput,
    GetPlanInput,
    GetPlanOutput,
    ListPlansInput,
    ListPlansOutput,
    PatchPlanInput,
    Plan,
    PlanSnapshotOutput,
    ReplanInput,
    StepSpec,
    UpdatePlanStepInput,
)
from .executor import plan_summary, render_snapshot, render_summary
from .prompts import (
    DECOMPOSE_SYSTEM_PROMPT,
    build_decompose_user_prompt,
    build_replan_user_prompt,
)
from .store import PlanStore, ensure_replan_allowed

# ---- 工具名（模型可见）----
CREATE_PLAN_TOOL = "create_plan"
GET_PLAN_TOOL = "get_plan"
LIST_PLANS_TOOL = "list_plans"
UPDATE_PLAN_STEP_TOOL = "update_plan_step"
PATCH_PLAN_TOOL = "patch_plan"
REPLAN_TOOL = "replan"
CANCEL_PLAN_TOOL = "cancel_plan"

# 计划工具统一版本
PLAN_TOOL_VERSION = "1.0.0"

# 权限键（RBAC 闸门 5 校验；--allow-permission 可收紧）
PLAN_READ_PERMISSION = "plan:read"
PLAN_WRITE_PERMISSION = "plan:write"

# 前置依赖名（闸门 8 校验健康状态；装配时由 toolchain 标记健康）
PLAN_STORE_DEPENDENCY = "plan-store"

# ---- 计划工具新增错误码 ----
# 工具未注入 LLM（build_plan_tools llm=None）时 create_plan / replan 的固定错误
PLAN_LLM_UNAVAILABLE = "PLAN_LLM_UNAVAILABLE"
# 调拆解 LLM 失败（网关重试耗尽或不可重试；按 LLMError.kind 决定 retry_scope）
PLAN_DECOMPOSE_FAILED = "PLAN_DECOMPOSE_FAILED"
# 拆解结果不是合法 JSON / 结构字段不合法 / 输出被截断
PLAN_DECOMPOSE_INVALID = "PLAN_DECOMPOSE_INVALID"
# 当前会话已存在活跃未完成计划，拒绝再建新计划
PLAN_ALREADY_ACTIVE = "PLAN_ALREADY_ACTIVE"

# 拆解结果步骤数上限（与进度卡展示上限对齐，防止上下文/卡片膨胀）
PLAN_MAX_STEPS = 12

# update_plan_step 落库的 observation / reason 长度上限
# （保护计划库与后续 get_plan 返回体，避免被模型长文本撑大）
PLAN_OBSERVATION_MAX_CHARS = 500

# create_plan / replan 内部要调 LLM 拆解步骤，超时需要覆盖一次模型调用
PLAN_LLM_TIMEOUT_S = 60.0


def _plan_error(
    code: str,
    message: str,
    *,
    retry_scope: str = "never",
) -> ToolBusinessError:
    """构造计划工具业务错误（统一错误码 + 可读描述 + 重试作用域）。"""
    return ToolBusinessError(code, message, retry_scope=retry_scope)  # type: ignore[arg-type]


def _require_owned_plan(
    store: PlanStore,
    plan_id: str,
    context: ExecutionContext,
) -> Plan:
    """按 plan_id 取计划并校验会话归属（不通过按不存在处理，不泄露存在性）。

    功能点（planning）：写工具（update/patch/replan/cancel）统一守卫，
    防止跨 trace 会话读写其它计划的运行期状态。
    """
    plan = store.get_plan(plan_id)
    if plan is None or plan.trace_id != context.trace_id:
        raise _plan_error("PLAN_NOT_FOUND", f"计划不存在: {plan_id}")
    return plan


def _truncate_text(text: str, limit: int) -> str:
    """去首尾空白并限长（超长截断并追加省略号）。"""
    stripped = text.strip()
    if len(stripped) <= limit:
        return stripped
    return stripped[: limit - 3] + "..."


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """从模型输出里提取首个 JSON 对象（容忍 markdown 代码围栏与前后解释文字）。"""
    raw = text.strip()
    if not raw:
        return None
    candidates = [raw]
    # 去掉 ```json ... ``` 围栏（模型常见的包裹方式）
    if raw.startswith("```"):
        lines = raw.splitlines()
        body = lines[1:] if lines and lines[0].strip().startswith("```") else lines
        if body and body[-1].strip() == "```":
            body = body[:-1]
        fenced = "\n".join(body).strip()
        if fenced:
            candidates.append(fenced)
    decoder = json.JSONDecoder()
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except ValueError:
            value = None
        if isinstance(value, dict):
            return value
        # 前后有解释文字：从第一个 { 起 raw_decode 一个完整对象
        start = candidate.find("{")
        if start >= 0:
            try:
                value, _ = decoder.raw_decode(candidate[start:])
            except ValueError:
                value = None
            if isinstance(value, dict):
                return value
    return None


def _invalid_decompose(message: str) -> ToolBusinessError:
    """构造拆解结果不合法错误（引导主模型换参数重试）。"""
    return _plan_error(
        PLAN_DECOMPOSE_INVALID,
        f"模型拆解结果不合法: {message}",
        retry_scope="new_args",
    )


def _normalize_string_list(value: Any, *, field: str, index: int) -> list[str]:
    """把拆解结果的字符串数组字段归一化（去空白、去空项、保序去重）。"""
    if value is None:
        return []
    if not isinstance(value, list) or not all(
        isinstance(item, str) for item in value
    ):
        raise _invalid_decompose(f"steps[{index}].{field} 必须是字符串数组")
    return list(dict.fromkeys(item.strip() for item in value if item.strip()))


def _parse_step_specs(content: str | None) -> list[StepSpec]:
    """解析拆解 LLM 输出为 StepSpec 列表（不信任模型输出）。

    功能点（planning）：模型输出可能带代码围栏/解释文字/额外字段甚至伪造
    status 字段；这里提取 JSON 对象、按白名单字段归一化后再交给 StepSpec
    (StrictModel) 校验，额外字段一律丢弃，模型无法预置步骤运行期状态。
    图结构（重复 id / 依赖存在性 / 无环）由 PlanStore 入库时统一校验。

    Raises:
        ToolBusinessError: PLAN_DECOMPOSE_INVALID（retry_scope="new_args"）。
    """
    if not content or not content.strip():
        raise _invalid_decompose("响应内容为空")
    obj = _extract_json_object(content)
    if obj is None:
        raise _invalid_decompose("响应不是合法 JSON 对象")
    raw_steps = obj.get("steps")
    if not isinstance(raw_steps, list) or not raw_steps:
        raise _invalid_decompose("缺少非空的 steps 数组")
    if len(raw_steps) > PLAN_MAX_STEPS:
        raise _invalid_decompose(
            f"步骤数 {len(raw_steps)} 超过上限 {PLAN_MAX_STEPS}"
        )
    steps: list[StepSpec] = []
    for index, item in enumerate(raw_steps):
        if not isinstance(item, dict):
            raise _invalid_decompose(f"steps[{index}] 必须是对象")
        raw_id = item.get("id")
        raw_objective = item.get("objective")
        if not isinstance(raw_id, str) or not raw_id.strip():
            raise _invalid_decompose(f"steps[{index}].id 必须是非空字符串")
        if not isinstance(raw_objective, str) or not raw_objective.strip():
            raise _invalid_decompose(f"steps[{index}].objective 必须是非空字符串")
        payload = {
            "id": raw_id.strip(),
            "objective": raw_objective.strip(),
            "depends_on": _normalize_string_list(
                item.get("depends_on"), field="depends_on", index=index
            ),
            "success_criteria": _normalize_string_list(
                item.get("success_criteria"), field="success_criteria", index=index
            ),
        }
        try:
            steps.append(StepSpec.model_validate(payload))
        except ValidationError as exc:
            errors = exc.errors()
            first = errors[0].get("msg") if errors else "字段校验失败"
            raise _invalid_decompose(
                f"steps[{index}] 字段校验失败: {first}"
            ) from exc
    return steps


async def _request_decomposition(
    llm: LLMProvider | None,
    messages: Sequence[Message],
    context: ExecutionContext,
) -> str:
    """调用拆解 LLM 并返回原始文本（异常统一映射为可读业务错误）。

    功能点（planning）：LLM 域重试唯一决策点在 llm/ 网关（RetryingProvider），
    工具策略已设 max_retries=0，这里绝不包第二层重试；只做错误分类映射。

    Raises:
        ToolBusinessError: PLAN_LLM_UNAVAILABLE / PLAN_DECOMPOSE_FAILED /
            PLAN_DECOMPOSE_INVALID（截断或空响应）。
    """
    if llm is None:
        raise _plan_error(
            PLAN_LLM_UNAVAILABLE,
            "计划工具未注入 LLM，无法拆解步骤（create_plan / replan 需要拆解模型）",
            retry_scope="never",
        )
    signal = context.signal
    if signal is not None:
        signal.throw_if_aborted()
    try:
        # 关键调用：走注入的 LLMProvider（共享会话配额账本与网关重试/超时）；
        # 不传 tools，避免拆解模型嵌套发起工具调用；temperature=0 降低随机性
        response = await llm.complete(
            messages,
            temperature=0.0,
            signal=signal,
        )
    except LLMError as exc:
        # 网关已做过有限重试：此处只按错误类型映射 retry_scope，不再自动重试
        retry_scope = (
            "after_recovery" if exc.kind in RETRYABLE_KINDS else "never"
        )
        raise _plan_error(
            PLAN_DECOMPOSE_FAILED,
            f"调用模型拆解步骤失败（{exc.kind.value}）：{exc}",
            retry_scope=retry_scope,
        ) from exc
    if signal is not None:
        signal.throw_if_aborted()
    if response.stop_reason == "aborted":
        if signal is not None:
            signal.throw_if_aborted()
        raise _plan_error(
            PLAN_DECOMPOSE_FAILED,
            "模型拆解被中止",
            retry_scope="after_recovery",
        )
    if response.stop_reason == "length":
        raise _plan_error(
            PLAN_DECOMPOSE_INVALID,
            "模型拆解输出因长度限制被截断（stop_reason=length）",
            retry_scope="new_args",
        )
    if response.stop_reason == "error":
        raise _plan_error(
            PLAN_DECOMPOSE_FAILED,
            "模型拆解以错误终态结束（stop_reason=error）",
            retry_scope="never",
        )
    content = response.content or ""
    if not content.strip():
        raise _plan_error(
            PLAN_DECOMPOSE_INVALID,
            "模型没有返回拆解内容（空响应）",
            retry_scope="new_args",
        )
    return content


# ---------------------------------------------------------------- handlers
# 说明：每个 handler 的签名遵循 runtime.contracts.Handler 协议
# （async (params, context) -> Mapping）；参数在进入 handler 前已过闸门 4 校验，
# runtime 传入的是 validated.model_dump()（嵌套模型已拍平为 dict），
# 这里仍做一次防御式 model_validate 重建强类型（与 local.py / fs_read.py 口径一致）。


def make_create_plan_handler(
    store: PlanStore,
    llm: LLMProvider | None = None,
    *,
    default_max_revisions: int = DEFAULT_MAX_REVISIONS,
):
    """构造 create_plan 的 handler：校验 → LLM 拆解 → 入库 → 返回 plan_id/快照。"""

    async def create_plan(
        params: Mapping[str, Any],
        context: ExecutionContext,
    ) -> Mapping[str, Any]:
        signal = context.signal
        if signal is not None:
            signal.throw_if_aborted()
        payload = CreatePlanInput.model_validate(params)
        goal = payload.goal.strip()
        if not goal:
            raise _plan_error(
                "PLAN_REQUIRES_GOAL", "计划必须有非空 goal", retry_scope="new_args"
            )
        constraints = [item.strip() for item in payload.constraints if item.strip()]
        # 单活跃计划守卫：同会话同时只允许一个 active 计划（进度卡与 finish_task
        # 闸门都只看最新活跃计划，多活跃会造成隐形阻塞）；放在调模型前省一次调用
        existing = store.find_active(trace_id=context.trace_id)
        if existing is not None:
            raise _plan_error(
                PLAN_ALREADY_ACTIVE,
                (
                    f"当前会话已有活跃计划 {existing.plan_id}（{existing.goal}）；"
                    "请先推进完成或 cancel_plan 后再创建新计划"
                ),
                retry_scope="never",
            )
        max_revisions = (
            payload.max_revisions
            if payload.max_revisions is not None
            else default_max_revisions
        )
        messages: list[Message] = [
            {"role": "system", "content": DECOMPOSE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": build_decompose_user_prompt(goal, constraints),
            },
        ]
        content = await _request_decomposition(llm, messages, context)
        steps = _parse_step_specs(content)
        # 关键调用：入库前由 Store 统一校验 DAG/预算等不变量并生成 plan_id；
        # 计划归属当前会话（trace/user/tenant），后续按 trace 取活跃计划与完成闸门
        plan = store.create_plan(
            goal=goal,
            constraints=constraints,
            steps=steps,
            max_revisions=max_revisions,
            trace_id=context.trace_id,
            user_id=context.user_id,
            tenant_id=context.tenant_id,
        )
        # 出参：plan_id + 摘要 + 快照（ready_steps 供主模型按 DAG 开始推进）
        return CreatePlanOutput(
            plan_id=plan.plan_id,
            summary=render_summary(plan),
            plan=render_snapshot(plan),
        ).model_dump()

    return create_plan


def make_get_plan_handler(store: PlanStore):
    """构造 get_plan 的 handler：读取计划快照与事件历史（缺省取活跃计划）。"""

    async def get_plan(
        params: Mapping[str, Any],
        context: ExecutionContext,
    ) -> Mapping[str, Any]:
        signal = context.signal
        if signal is not None:
            signal.throw_if_aborted()
        payload = GetPlanInput.model_validate(params)
        plan: Plan | None = None
        if payload.plan_id:
            candidate = store.get_plan(payload.plan_id)
            # 会话归属校验：不属于当前 trace 的计划按不存在处理（不泄露存在性）
            if candidate is not None and candidate.trace_id == context.trace_id:
                plan = candidate
        else:
            plan = store.find_active(trace_id=context.trace_id)
        if plan is None:
            return GetPlanOutput(plan=None, events=[]).model_dump()
        return GetPlanOutput(
            plan=render_snapshot(plan),
            events=store.list_events(plan.plan_id),
        ).model_dump()

    return get_plan


def make_list_plans_handler(store: PlanStore):
    """构造 list_plans 的 handler：列出当前会话的历史计划摘要。"""

    async def list_plans(
        params: Mapping[str, Any],
        context: ExecutionContext,
    ) -> Mapping[str, Any]:
        signal = context.signal
        if signal is not None:
            signal.throw_if_aborted()
        payload = ListPlansInput.model_validate(params)
        # 功能点（planning）：按 context.trace_id 限定当前会话，状态过滤与条数上限
        # 由入参模型（limit 1..100）与 Store 查询共同约束
        plans = store.list_plans(
            status=payload.status,
            limit=payload.limit,
            trace_id=context.trace_id,
        )
        return ListPlansOutput(
            plans=[plan_summary(plan) for plan in plans]
        ).model_dump()

    return list_plans


def make_update_plan_step_handler(store: PlanStore):
    """构造 update_plan_step 的 handler：按 action 分派 PlanStore 状态迁移。"""

    async def update_plan_step(
        params: Mapping[str, Any],
        context: ExecutionContext,
    ) -> Mapping[str, Any]:
        signal = context.signal
        if signal is not None:
            signal.throw_if_aborted()
        payload = UpdatePlanStepInput.model_validate(params)
        _require_owned_plan(store, payload.plan_id, context)
        # observation / reason 会落到计划库与事件历史：写入前限长，
        # 保护存储与后续 get_plan 返回体（ResultGovernor 只治理模型可见输出）
        observation = _truncate_text(
            payload.observation or "", PLAN_OBSERVATION_MAX_CHARS
        )
        reason = _truncate_text(payload.reason or "", PLAN_OBSERVATION_MAX_CHARS)
        # 关键调用：action -> PlanStore 状态迁移；依赖就绪/版本/当前状态
        # 全部由 Store 裁决（handler 不重复状态机），失败抛 ToolBusinessError
        # 由 runtime 治理成错误回执给模型
        if payload.action == "start":
            plan = store.start_step(
                payload.plan_id, payload.step_id, payload.expected_version
            )
        elif payload.action == "complete":
            plan = store.complete_step(
                payload.plan_id,
                payload.step_id,
                observation,
                payload.expected_version,
            )
        elif payload.action == "fail":
            plan = store.fail_step(
                payload.plan_id,
                payload.step_id,
                reason,
                payload.expected_version,
            )
        elif payload.action == "block":
            plan = store.block_step(
                payload.plan_id,
                payload.step_id,
                reason,
                payload.expected_version,
            )
        else:  # pragma: no cover - StepAction 是 Literal，pydantic 已穷尽
            raise _plan_error(
                "INVALID_ARGUMENT",
                f"未知的步骤动作: {payload.action}",
                retry_scope="new_args",
            )
        return PlanSnapshotOutput(plan=render_snapshot(plan)).model_dump()

    return update_plan_step


def make_patch_plan_handler(store: PlanStore):
    """构造 patch_plan 的 handler：结构化局部修订（原子提交）。"""

    async def patch_plan(
        params: Mapping[str, Any],
        context: ExecutionContext,
    ) -> Mapping[str, Any]:
        signal = context.signal
        if signal is not None:
            signal.throw_if_aborted()
        # 入参来自 runtime 的 model_dump()，嵌套模型（replace_step/skip_step）
        # 已拍平为 dict，这里重建强类型后再交给 Store
        payload = PatchPlanInput.model_validate(params)
        _require_owned_plan(store, payload.plan_id, context)
        # 关键调用：Store 在锁内原子校验 active/版本/修订预算/reason/图合法/
        # skip 改接并提交（version+1、revision_count+1、写 patched 事件）
        plan = store.patch_plan(payload.plan_id, payload)
        return PlanSnapshotOutput(plan=render_snapshot(plan)).model_dump()

    return patch_plan


def make_replan_handler(store: PlanStore, llm: LLMProvider | None = None):
    """构造 replan 的 handler：预检 → LLM 重建剩余步骤 → Store 重规划。"""

    async def replan(
        params: Mapping[str, Any],
        context: ExecutionContext,
    ) -> Mapping[str, Any]:
        signal = context.signal
        if signal is not None:
            signal.throw_if_aborted()
        payload = ReplanInput.model_validate(params)
        plan = _require_owned_plan(store, payload.plan_id, context)
        # 功能点（planning）：调拆解模型前先做只读预检（与 apply_replan 共用
        # ensure_replan_allowed 口径：active / 版本 / 修订预算 / reason），
        # 避免必然被 Store 拒绝的请求白花一次模型调用；最终仍由 store.replan 锁内复核
        reason = ensure_replan_allowed(
            plan,
            reason=payload.reason,
            expected_version=payload.expected_version,
        )
        hint = payload.hint.strip() if payload.hint else None
        messages: list[Message] = [
            {"role": "system", "content": DECOMPOSE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": build_replan_user_prompt(
                    plan, reason=reason, hint=hint
                ),
            },
        ]
        content = await _request_decomposition(llm, messages, context)
        remaining_steps = _parse_step_specs(content)
        # 关键调用：保留 completed/skipped，移除未完成旧步骤并写入新路线
        # （ID 冲突/依赖不可用/图校验由 Store 再次兜底）
        updated = store.replan(
            payload.plan_id,
            reason=reason,
            expected_version=payload.expected_version,
            remaining_steps=remaining_steps,
        )
        return PlanSnapshotOutput(plan=render_snapshot(updated)).model_dump()

    return replan


def make_cancel_plan_handler(store: PlanStore):
    """构造 cancel_plan 的 handler：终止计划并保留记录。"""

    async def cancel_plan(
        params: Mapping[str, Any],
        context: ExecutionContext,
    ) -> Mapping[str, Any]:
        signal = context.signal
        if signal is not None:
            signal.throw_if_aborted()
        payload = CancelPlanInput.model_validate(params)
        _require_owned_plan(store, payload.plan_id, context)
        # 关键调用：Store 负责幂等（已取消直接返回）与拒绝（已完成/空理由）
        plan = store.cancel_plan(payload.plan_id, payload.reason)
        return PlanSnapshotOutput(plan=render_snapshot(plan)).model_dump()

    return cancel_plan


# ---------------------------------------------------------------- 工具装配


def build_plan_tools(
    store: PlanStore,
    llm: LLMProvider | None = None,
    *,
    default_max_revisions: int = DEFAULT_MAX_REVISIONS,
) -> tuple[ToolDefinition, ...]:
    """装配七个计划工具（create/get/list/update_step/patch/replan/cancel）。

    Args:
        store: 计划存储（工具 handler 委托对象）。
        llm: 供 create_plan / replan 内部 LLM 拆解步骤使用；None 时这两个
            工具返回可读错误 PLAN_LLM_UNAVAILABLE（其余五个工具不受影响）。
        default_max_revisions: 默认修订预算（来自 Settings.agent_plan_max_revisions）。

    Returns:
        七个 ToolDefinition（增删改查 + 流程控制）。
    """
    write_deps = (PLAN_STORE_DEPENDENCY,)
    return (
        ToolDefinition(
            name=CREATE_PLAN_TOOL,
            version=PLAN_TOOL_VERSION,
            description=(
                "为复杂任务创建显式计划：说明目标与约束，由系统校验并拆解入库"
                "为可验收步骤，返回 plan_id、摘要与可执行步骤（ready_steps）"
            ),
            input_model=CreatePlanInput,
            output_model=CreatePlanOutput,
            handler=make_create_plan_handler(
                store, llm, default_max_revisions=default_max_revisions
            ),
            policy=ToolPolicy(
                # 内部计划状态写入：幂等写免人工审批；内部调 LLM，禁止执行层重放
                effect="idempotent_write",
                risk="low",
                permission=PLAN_WRITE_PERMISSION,
                timeout_s=PLAN_LLM_TIMEOUT_S,
                max_retries=0,
                dependencies=write_deps,
            ),
            source="local",
        ),
        ToolDefinition(
            name=GET_PLAN_TOOL,
            version=PLAN_TOOL_VERSION,
            description=(
                "读取计划快照：步骤状态、就绪步骤、进度统计与修订/状态事件历史；"
                "不传 plan_id 时取当前会话的活跃计划"
            ),
            input_model=GetPlanInput,
            output_model=GetPlanOutput,
            handler=make_get_plan_handler(store),
            policy=ToolPolicy(
                effect="read",
                risk="low",
                permission=PLAN_READ_PERMISSION,
                timeout_s=3.0,
                dependencies=write_deps,
            ),
            source="local",
        ),
        ToolDefinition(
            name=LIST_PLANS_TOOL,
            version=PLAN_TOOL_VERSION,
            description="列出当前会话的历史计划摘要（可按状态过滤）",
            input_model=ListPlansInput,
            output_model=ListPlansOutput,
            handler=make_list_plans_handler(store),
            policy=ToolPolicy(
                effect="read",
                risk="low",
                permission=PLAN_READ_PERMISSION,
                timeout_s=3.0,
                dependencies=write_deps,
            ),
            source="local",
        ),
        ToolDefinition(
            name=UPDATE_PLAN_STEP_TOOL,
            version=PLAN_TOOL_VERSION,
            description=(
                "对计划步骤提案状态迁移：start / complete / block / fail；"
                "action=complete 必须携带 observation（本轮工具实际观测摘要），"
                "是否通过由 PlanStore 的依赖与版本规则裁决"
            ),
            input_model=UpdatePlanStepInput,
            output_model=PlanSnapshotOutput,
            handler=make_update_plan_step_handler(store),
            policy=ToolPolicy(
                effect="idempotent_write",
                risk="low",
                permission=PLAN_WRITE_PERMISSION,
                timeout_s=3.0,
                dependencies=write_deps,
            ),
            source="local",
        ),
        ToolDefinition(
            name=PATCH_PLAN_TOOL,
            version=PLAN_TOOL_VERSION,
            description=(
                "局部修订计划（原子提交）：替换/追加步骤、改接依赖或跳过步骤；"
                "必须提供 reason 与 expected_version（乐观并发）"
            ),
            input_model=PatchPlanInput,
            output_model=PlanSnapshotOutput,
            handler=make_patch_plan_handler(store),
            policy=ToolPolicy(
                effect="idempotent_write",
                risk="low",
                permission=PLAN_WRITE_PERMISSION,
                timeout_s=3.0,
                dependencies=write_deps,
            ),
            source="local",
        ),
        ToolDefinition(
            name=REPLAN_TOOL,
            version=PLAN_TOOL_VERSION,
            description=(
                "路线失效时重建剩余步骤：保留已完成步骤，对未完成部分重新拆解；"
                "必须提供 reason 与 expected_version"
            ),
            input_model=ReplanInput,
            output_model=PlanSnapshotOutput,
            handler=make_replan_handler(store, llm),
            policy=ToolPolicy(
                effect="idempotent_write",
                risk="low",
                permission=PLAN_WRITE_PERMISSION,
                timeout_s=PLAN_LLM_TIMEOUT_S,
                max_retries=0,
                dependencies=write_deps,
            ),
            source="local",
        ),
        ToolDefinition(
            name=CANCEL_PLAN_TOOL,
            version=PLAN_TOOL_VERSION,
            description="终止当前计划并保留记录（不物理删除）；必须提供 reason",
            input_model=CancelPlanInput,
            output_model=PlanSnapshotOutput,
            handler=make_cancel_plan_handler(store),
            policy=ToolPolicy(
                effect="idempotent_write",
                risk="low",
                permission=PLAN_WRITE_PERMISSION,
                timeout_s=3.0,
                dependencies=write_deps,
            ),
            source="local",
        ),
    )


__all__ = [
    "CANCEL_PLAN_TOOL",
    "CREATE_PLAN_TOOL",
    "GET_PLAN_TOOL",
    "LIST_PLANS_TOOL",
    "PATCH_PLAN_TOOL",
    "PLAN_ALREADY_ACTIVE",
    "PLAN_DECOMPOSE_FAILED",
    "PLAN_DECOMPOSE_INVALID",
    "PLAN_LLM_TIMEOUT_S",
    "PLAN_LLM_UNAVAILABLE",
    "PLAN_MAX_STEPS",
    "PLAN_OBSERVATION_MAX_CHARS",
    "PLAN_READ_PERMISSION",
    "PLAN_STORE_DEPENDENCY",
    "PLAN_TOOL_VERSION",
    "PLAN_WRITE_PERMISSION",
    "REPLAN_TOOL",
    "UPDATE_PLAN_STEP_TOOL",
    "build_plan_tools",
    "make_cancel_plan_handler",
    "make_create_plan_handler",
    "make_get_plan_handler",
    "make_list_plans_handler",
    "make_patch_plan_handler",
    "make_replan_handler",
    "make_update_plan_step_handler",
]
