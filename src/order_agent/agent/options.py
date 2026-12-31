"""AgentLoop 的可选装配项：把提示词、模型名、回调、钩子与观测组件收进一个对象。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ..audit.decision import DecisionAuditor
from ..llm.quota import LLMQuota
from ..runtime.governor import ResultGovernor
from ..runtime.registry import ToolSnapshot
from ..trace.contracts import TraceSink
from .hooks import AgentHooks
from .tool_dispatch import DEFAULT_CALL_RETRY_BUDGET, Approver, Confirmer


@dataclass(frozen=True, slots=True)
class AgentLoopOptions:
    """AgentLoop 的可选装配项（必填依赖 llm/snapshot/runtime/context 除外）。

    Attributes:
        model: 使用的模型名；为 None 时取客户端的 ``model`` 属性。
        system_prompt: 会话 system 提示词；为 None 时不注入 system 消息。
            内核不内置任何业务提示词，由装配层按需传入（如 DEFAULT_SYSTEM_PROMPT）。
        quota: 会话级配额账本；为 None 时不做轮次级配额。
        approver: 审批凭证签发方；为 None 时需要审批的工具一律不放行。
        confirmer: 用户确认方；为 None 时需要确认的工具一律不放行。
            审批与确认是两条独立通道：前者是系统侧的一次性凭证，
            后者是用户当场点头。两者都指向"人"时一次交互即可同时满足。
        call_retry_budget: 同一 (工具, 参数) 在一次会话内最多执行几次。
            超过后模型再原样重调也不再执行。
        snapshot_provider: 提供最新工具快照的可调用对象。
            运行中禁用某个 MCP Server 时它会重建快照，
            被禁的工具从模型可见范围里消失；为 None 时固定用初始快照。
        hooks: 阶段钩子集合（上下文变换链 / 停止护栏 / 结果映射），
            业务扩展只接 hook 不改 loop；为 None 时全部走内核默认行为
            （无上下文变换、不设护栏、严格模式 finalize_outcome）。
        governor: 结果治理唯一关卡（功能点：Raw -> Controlled）；为 None 时
            由 loop 用 decision_auditor / trace_sink 自动装配默认关卡。
        decision_auditor: 决策审计器（功能点：判断点同步落证）；为 None 时
            自动装配默认实例（无 sink，仅 trace）。
        trace_sink: trace 落点（功能点：运行观测）；为 None 时用 NoopTraceSink。
    """

    model: str | None = None
    system_prompt: str | None = None
    quota: LLMQuota | None = None
    approver: Approver | None = None
    confirmer: Confirmer | None = None
    call_retry_budget: int = DEFAULT_CALL_RETRY_BUDGET
    snapshot_provider: Callable[[], ToolSnapshot] | None = None
    hooks: AgentHooks | None = None
    # ---- 结果治理 / 审计 / 观测（功能点：v2 治理链路装配项）----
    governor: ResultGovernor | None = None
    decision_auditor: DecisionAuditor | None = None
    trace_sink: TraceSink | None = None
