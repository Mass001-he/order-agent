"""计划层提示词：create_plan / replan 内部 LLM 拆解步骤用（与业务系统提示分离）。

分工：
- 主对话模型看到的规划规则在 ``agent/prompts.py`` 的 PLANNING_PROMPT；
- 本模块只服务「工具内部再调一次 LLM 拆解步骤」：要求模型只输出 JSON 步骤列表
  并约束粒度与验收标准（StepSpec 契约），解析与校验由工具 handler 负责。

使用点：planning/tools.py 的 create_plan / replan handler 内部调用
``DECOMPOSE_SYSTEM_PROMPT`` + ``build_decompose_user_prompt`` /
``build_replan_user_prompt``，通过注入的 ``LLMProvider.complete`` 完成拆解
（传 context.signal 感知本轮中止）。
"""

from __future__ import annotations

from collections.abc import Sequence

from .contracts import Plan

# 拆解步骤的系统提示：只输出 JSON 对象，字段严格对齐 StepSpec
DECOMPOSE_SYSTEM_PROMPT = """你是任务规划助手。给定目标（goal）与约束（constraints），
把任务拆解成可验收的步骤列表，只输出一个 JSON 对象，不要输出任何解释文字。

输出 JSON 结构：
{"steps": [
  {"id": "step-1", "objective": "...", "depends_on": [], "success_criteria": ["..."]}
]}

规则：
1. id 使用短横线小写标识（step-1、step-2 ...），全局唯一；
2. objective 描述「完成后应产生的新事实/可验收结果」，不要写"然后做某动作"这类空泛描述；
3. depends_on 只能引用列表内其他步骤的 id，依赖图必须无环；
4. success_criteria 是事前可验证的验收标准（至少一条），提示后续需要收集哪类观测；
5. 步骤粒度适中：单步可由一次工具调用或一次判断完成；只保留必要依赖；
6. 不得编造约束里没有的工具、数据源或权限。"""


def build_decompose_user_prompt(
    goal: str,
    constraints: Sequence[str],
    *,
    hint: str | None = None,
) -> str:
    """构造拆解步骤的用户提示。

    Args:
        goal: 任务总目标。
        constraints: 不可逾越的边界。
        hint: 可选方向提示（replan 时说明新路线方向）。

    Returns:
        给拆解 LLM 的用户提示文本。
    """
    lines = [f"目标：{goal}"]
    if constraints:
        lines.append("约束：")
        lines.extend(f"- {item}" for item in constraints)
    else:
        lines.append("约束：无")
    if hint:
        lines.append(f"方向提示：{hint}")
    lines.append("请输出符合结构的 JSON 步骤列表。")
    return "\n".join(lines)


def build_replan_user_prompt(
    plan: Plan,
    *,
    reason: str,
    hint: str | None = None,
) -> str:
    """构造路线重规划（replan）的用户提示。

    功能点（planning）：把当前计划的事实（已完成步骤及其观测、已跳过/
    已废弃步骤、失效原因与方向提示）喂给拆解 LLM，只重建剩余步骤。
    关键约束与 Store.apply_replan 对齐：新 id 不得与保留步骤冲突，
    depends_on 只能指向已完成步骤或本次新步骤。

    Args:
        plan: 当前计划（已通过 active/版本/预算/reason 预检）。
        reason: 路线失效原因（必填）。
        hint: 可选方向提示。

    Returns:
        给拆解 LLM 的用户提示文本。
    """
    lines = [f"目标：{plan.goal}"]
    if plan.constraints:
        lines.append("约束：")
        lines.extend(f"- {item}" for item in plan.constraints)
    else:
        lines.append("约束：无")

    completed = [step for step in plan.steps if step.status == "completed"]
    if completed:
        lines.append("已完成步骤（保留在计划中，不要重复实现；可作为新步骤依赖）：")
        for step in completed:
            observation = (
                "；".join(step.observations) if step.observations else "无"
            )
            lines.append(f"- {step.id}：{step.objective}（观测：{observation}）")
        lines.append(
            "可作为依赖的已完成步骤 id：" + ", ".join(s.id for s in completed)
        )
    else:
        lines.append("已完成步骤：无")

    skipped = [step for step in plan.steps if step.status == "skipped"]
    if skipped:
        lines.append(
            "已跳过步骤（id 不可复用、不可作为依赖）："
            + ", ".join(step.id for step in skipped)
        )

    removed = [
        step
        for step in plan.steps
        if step.status not in ("completed", "skipped")
    ]
    if removed:
        lines.append("已废弃的未完成步骤（将被移除，不要原样照搬）：")
        lines.extend(f"- {step.id}：{step.objective}" for step in removed)

    lines.append(f"原路线失效原因：{reason}")
    if hint:
        lines.append(f"方向提示：{hint}")
    lines.extend(
        [
            "请只输出新的剩余步骤 JSON 对象（结构同上）；",
            "新步骤 id 不得与已完成/已跳过步骤 id 冲突；",
            "depends_on 只能引用已完成步骤 id 或本次新步骤 id；",
            "至少输出一个剩余步骤；若确实无法继续，不要输出空列表，应终止计划。",
        ]
    )
    return "\n".join(lines)


__all__ = [
    "DECOMPOSE_SYSTEM_PROMPT",
    "build_decompose_user_prompt",
    "build_replan_user_prompt",
]
