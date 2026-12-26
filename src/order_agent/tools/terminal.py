"""本地工具 finish_task：显式宣告任务完成并提交最终结果。

严格模式下的完成契约：自然停（模型不再调工具）不算完成，
只有 terminal 工具成功执行、或护栏显式裁决 completed=True 才算完成。
finish_task 是默认的 terminal 工具：
- 工具定义带 terminal=True，整批工具结果全部为成功执行的 terminal 工具时，
  loop 内核终止本轮并以最后一条的完成声明收束；
- 出参含 message（给用户的完成说明）与 artifact（可选的结构化交付物），
  调用方据此得到 RunOutcome.completed=True 与 RunOutcome.artifact。

约束：effect=read / risk=low，免审批；不访问网络、不写数据库。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from pydantic import Field

from ..runtime.contracts import ExecutionContext, StrictModel
from ..runtime.policy import ToolPolicy
from ..runtime.registry import ToolDefinition

# 工具名：loop/测试按它识别默认的完成宣告工具
FINISH_TASK_TOOL_NAME = "finish_task"

# 权限名：调用 finish_task 需要的 RBAC 权限
FINISH_TASK_PERMISSION = "task:finish"


class FinishTaskInput(StrictModel):
    """finish_task 入参。"""

    message: str = Field(default="任务已完成", description="给用户的完成说明")
    artifact: dict[str, Any] | None = Field(
        default=None, description="可选的结构化交付物（JSON 对象）"
    )


class FinishTaskOutput(StrictModel):
    """finish_task 出参：显式完成声明（loop 内核按 JSON 对象解析 message / artifact）。"""

    ok: Literal[True] = True
    completed: Literal[True] = True
    message: str
    artifact: dict[str, Any] | None = None


async def finish_task(
    params: Mapping[str, Any],
    context: ExecutionContext,
) -> Mapping[str, Any]:
    """宣告当前任务完成并提交最终结果。

    Args:
        params: 工具入参，须符合 FinishTaskInput（message / artifact）。
        context: 执行上下文（中止时立即退回 ABORTED）。

    Returns:
        FinishTaskOutput 的字典形式。
    """
    signal = context.signal
    if signal is not None:
        signal.throw_if_aborted()
    # 防御式再校验：即使闸门已放过，这里也不信任入参
    payload = FinishTaskInput.model_validate(params)
    return FinishTaskOutput(
        message=payload.message,
        artifact=payload.artifact,
    ).model_dump()


def build_finish_task_tool() -> ToolDefinition:
    """装配 finish_task 工具定义（terminal=True，免审批）。

    Returns:
        finish_task 的 ToolDefinition。
    """
    return ToolDefinition(
        name=FINISH_TASK_TOOL_NAME,
        version="1.0.0",
        description=(
            "在当前轮显式宣告任务完成并提交最终结果；"
            "仅当确实完成用户请求时调用，调用后本轮立即结束"
        ),
        input_model=FinishTaskInput,
        output_model=FinishTaskOutput,
        handler=finish_task,
        policy=ToolPolicy(
            effect="read",
            risk="low",
            permission=FINISH_TASK_PERMISSION,
            timeout_s=1.0,
        ),
        source="local",
        terminal=True,
    )
