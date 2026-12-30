"""AgentLoop 的可选装配项：把提示词、模型名、回调、护栏钩子与观测组件收进一个对象。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ..audit.decision import DecisionAuditor
from ..llm.quota import LLMQuota
from ..runtime.governor import ResultGovernor
from ..runtime.registry import ToolSnapshot
from ..trace.contracts import TraceSink
from .contracts import GuardVerdict, LoopResult, RunOutcome, TurnReport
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
        finish_turn: 护栏钩子（如 LoopGuard.after_turn）。仅在"默认调度
            将继续下一轮"的轮次（整批工具已分发、非中止、非 terminal 终止）
            调用，返回 action="end" 的 GuardVerdict 叫停本次 run；
            抛异常按 fail-closed 收束（failed / GUARD_ERROR）。
            为 None 时不设任何护栏（只靠终端/中止/自然停收束）。
        finalize: 结果映射钩子（如 LoopGuard.finalize）；把内核的 LoopResult
            映射为对外 RunOutcome。默认用严格模式映射 finalize_outcome；
            钩子抛异常按 fail-closed 返回 failed / GUARD_ERROR，
            并保留 result.text。
        governor: 结果治理唯一关卡（功能点：Raw -> Controlled）；为 None 时
            由 loop 用 decision_auditor / trace_sink 自动装配默认关卡。
        decision_auditor: 决策审计器（功能点：判断点同步落证）；为 None 时
            自动装配默认实例（无 sink，仅 trace）。
        trace_sink: trace 落点（功能点：运行观测）；为 None 时用 NoopTraceSink。
        context_budget_chars: 模型调用前 tool 消息 content 总字符预算；
            None 或 <=0 表示不做上下文压缩（功能点：上下文预算控制）。
        plan_context_provider: 计划进度卡提供方（功能点：planning）。
            每轮推理前调用，返回当前计划状态文本；非空时由 call_model 临时
            拼进本轮请求的 system 前缀（不写入消息历史）。为 None 时不注入；
            提供方抛异常只告警按 None 处理（不打断主循环）。
    """

    model: str | None = None
    system_prompt: str | None = None
    quota: LLMQuota | None = None
    approver: Approver | None = None
    confirmer: Confirmer | None = None
    call_retry_budget: int = DEFAULT_CALL_RETRY_BUDGET
    snapshot_provider: Callable[[], ToolSnapshot] | None = None
    finish_turn: Callable[[TurnReport], GuardVerdict | None] | None = None
    finalize: Callable[[LoopResult], RunOutcome] | None = None
    # ---- 结果治理 / 审计 / 观测 / 上下文预算（功能点：v2 治理链路装配项）----
    governor: ResultGovernor | None = None
    decision_auditor: DecisionAuditor | None = None
    trace_sink: TraceSink | None = None
    context_budget_chars: int | None = None
    # ---- planning：每轮注入的计划进度卡（不写入历史消息）----
    plan_context_provider: Callable[[], str | None] | None = None
