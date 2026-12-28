"""工具调用分发：审批/确认、同参重试预算、结果治理与写回。

从 agent/loop.py 拆出的工具阶段（阶段 3/4）：
- ToolDispatcher.dispatch：逐笔调用发 tool_execution_start/end，执行并经
  ResultGovernor 治理后返回 GovernedResult 三件套（功能点：Tool Result 必须
  先治理为受控结果，才能进入模型 Context）；
- ToolDispatcher._invoke：同参失败计数预算、预检、审批/确认双通道与
  runtime.invoke（功能点：审批/确认/预算/中止判断点同步落决策审计，
  返回值恒为 RawToolResult，治理由 dispatch 统一收口）；
- write_tool_results：把受控结果写回历史（成对发 message 事件）；
- fingerprint：同参重调预算的工具调用指纹。

约束：不依赖 agent.loop，避免循环依赖。
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any, Literal

from ..approvals.contracts import ApprovalPending
from ..audit.contracts import DecisionAuditError, DecisionPoint, DecisionVerdict
from ..audit.decision import DecisionAuditor
from ..llm.contracts import Message
from ..runtime.contracts import ExecutionContext, ToolCall
from ..runtime.executor import ToolRuntime
from ..runtime.governor import ResultGovernor
from ..runtime.registry import ToolDefinition, ToolSnapshot
from ..runtime.results import (
    ControlledToolResult,
    GovernedResult,
    RawToolResult,
    aborted_result,
    error_result,
)
from ..trace.contracts import NoopTraceSink, TraceSink
from .emitter import EventEmitter
from .events import (
    ApprovalRequested,
    ApprovalResolved,
    MessageEnd,
    MessageStart,
    ToolExecutionEnd,
    ToolExecutionStart,
)
from .tool_call_adapter import to_provider_tool_message

logger = logging.getLogger(__name__)

# 审批凭证签发方：(调用, 工具) -> 是否放行
Approver = Callable[[ToolCall, ToolDefinition], bool]

# 用户当场确认方：(调用, 工具) -> 是否确认
Confirmer = Callable[[ToolCall, ToolDefinition], bool]

# 同一 (工具, 参数) 在一次会话内的默认执行次数上限
DEFAULT_CALL_RETRY_BUDGET = 2


def fingerprint(call: ToolCall) -> str:
    """工具调用的指纹：工具名 + 规范化参数。

    参数要排序后序列化，否则 ``{"a":1,"b":2}`` 与 ``{"b":2,"a":1}``
    会被当成两次不同的调用，预算就漏了。

    Args:
        call: 工具调用。

    Returns:
        指纹字符串。
    """
    payload = json.dumps(call.arguments, ensure_ascii=False, sort_keys=True, default=str)
    return f"{call.name}|{payload}"


def write_tool_results(
    messages: list[Message],
    invalid: Sequence[ControlledToolResult],
    results: Sequence[ControlledToolResult],
    emitter: EventEmitter,
) -> None:
    """阶段 4：把受控工具结果写回历史，保持 tool_call 与回执成对。

    功能点：写入 messages 的只有经 ResultGovernor 治理后的
    ControlledToolResult（模型可见口径），本函数不接受任何原始结果。

    每条 tool 消息写入历史时成对发 message_start / message_end。

    Args:
        messages: 对话历史（原地追加）。
        invalid: 参数非法调用的受控回执（已治理）。
        results: 每次工具调用的受控结果（已治理）。
        emitter: 事件发射器。
    """
    # 参数非法的调用也要回一条 tool 消息，否则下一轮会因缺少回执被拒绝
    for receipt in invalid:
        tool_message = to_provider_tool_message(receipt)
        messages.append(tool_message)
        emitter.emit(MessageStart(message=dict(tool_message)))
        emitter.emit(MessageEnd(message=dict(tool_message)))
    for result in results:
        tool_message = to_provider_tool_message(result)
        messages.append(tool_message)
        emitter.emit(MessageStart(message=dict(tool_message)))
        emitter.emit(MessageEnd(message=dict(tool_message)))


class ToolDispatcher:
    """一次会话内的工具调用分发器。

    持有跨轮次的同参失败计数（指纹 -> 失败次数）；reset() 时清空。
    功能点：所有工具路径（执行/闸门拒绝/预算超限/审批未过/中止）都产出
    RawToolResult，统一经 ResultGovernor 治理为受控结果后才对外返回。
    """

    def __init__(
        self,
        runtime: ToolRuntime,
        *,
        approver: Approver | None = None,
        confirmer: Confirmer | None = None,
        call_retry_budget: int = DEFAULT_CALL_RETRY_BUDGET,
        governor: ResultGovernor | None = None,
        decision_auditor: DecisionAuditor | None = None,
        trace: TraceSink | None = None,
    ) -> None:
        """初始化分发器。

        Args:
            runtime: 工具运行时，负责八道闸门与执行。
            approver: 审批凭证签发方；为 None 时需要审批的工具一律不放行。
            confirmer: 用户确认方；为 None 时需要确认的工具一律不放行。
                审批与确认是两条独立通道：前者是系统侧的一次性凭证，
                后者是用户当场点头。两者都指向"人"时一次交互即可同时满足。
            call_retry_budget: 同一 (工具, 参数) 在一次会话内最多执行几次。
                超过后模型再原样重调也不再执行。
            governor: 结果治理唯一关卡（功能点：Raw -> Controlled）；为 None
                时用 decision_auditor / trace 自动装配默认关卡。
            decision_auditor: 决策审计器（功能点：审批/预算/中止判断点落证）；
                为 None 时用默认实例（无 sink）。
            trace: trace 落点；为 None 时用 NoopTraceSink。
        """
        self._runtime = runtime
        self._approver = approver
        self._confirmer = confirmer
        self._call_retry_budget = max(call_retry_budget, 0)
        self._call_failures: dict[str, int] = {}
        # ---- v2 治理 / 审计 / 观测装配（功能点）----
        self._trace: TraceSink = trace if trace is not None else NoopTraceSink()
        self._decision_auditor: DecisionAuditor = (
            decision_auditor if decision_auditor is not None else DecisionAuditor()
        )
        self._governor: ResultGovernor = (
            governor
            if governor is not None
            else ResultGovernor(
                decision_auditor=self._decision_auditor,
                trace_sink=self._trace,
            )
        )

    def reset(self) -> None:
        """清空同参失败计数（新会话重新算预算）。"""
        self._call_failures.clear()

    def _audit_decision(
        self,
        call: ToolCall,
        tool: ToolDefinition | None,
        context: ExecutionContext,
        *,
        decision_point: DecisionPoint,
        verdict: DecisionVerdict,
        reason_code: str,
        actor: Literal["model", "gate", "approval", "governance", "loop"] = "loop",
        round_no: int | None = None,
        detail: dict[str, Any] | None = None,
        strict: bool = True,
    ) -> str:
        """落一条 loop 侧决策审计（功能点：审批/预算/中止等判断点同步落证）。

        strict=True 时写失败按 DecisionAuditor 的风险分级处理（高风险/带副作用
        fail-closed 上抛 DecisionAuditError）；strict=False 用于"已经拦截"的
        决策（如预算超限/中止/审批未过），落证失败只记错误日志、不改变拦截结果。

        Args:
            call: 工具调用。
            tool: 工具定义（可空，用于补齐策略元数据）。
            context: 执行上下文（提供 trace_id / user_id / tenant_id）。
            decision_point: 决策点。
            verdict: 决策结论。
            reason_code: 机器可读原因码。
            actor: 决策主体。
            round_no: 所属轮次编号。
            detail: 结构化附加事实（不得放敏感原文）。
            strict: 落证失败是否上抛（False 降级为错误日志）。

        Returns:
            decision_id；strict=False 且落证失败时返回空串。
        """
        policy = tool.policy if tool is not None else None
        try:
            record = self._decision_auditor.emit(
                decision_point=decision_point,
                actor=actor,
                verdict=verdict,
                trace_id=context.trace_id,
                round_no=round_no,
                user_id=context.user_id,
                tenant_id=context.tenant_id,
                tool_call_id=call.id,
                tool_name=tool.name if tool is not None else call.name,
                tool_version=tool.version if tool is not None else "",
                source=tool.source if tool is not None else "",
                risk=policy.risk if policy is not None else "",
                effect=policy.effect if policy is not None else "",
                audit_level=policy.audit_level if policy is not None else "",
                reason_code=reason_code,
                args=call.arguments,
                detail=detail,
            )
        except DecisionAuditError as exc:
            if strict:
                raise
            logger.error(
                "decision_audit_block_failed point=%s call_id=%s code=%s err=%s",
                decision_point,
                call.id,
                reason_code,
                exc,
            )
            return ""
        return record.decision_id

    def _govern(
        self,
        raw: RawToolResult,
        tool: ToolDefinition | None,
        context: ExecutionContext,
        round_no: int | None,
    ) -> GovernedResult:
        """治理一条原始结果（功能点：dispatch 内唯一的 Raw -> Controlled 入口）。

        Args:
            raw: 原始工具结果。
            tool: 工具定义（提供策略覆盖：体积/超限/脱敏/信任级别）。
            context: 执行上下文。
            round_no: 所属轮次编号。

        Returns:
            GovernedResult 三件套。
        """
        return self._governor.govern(
            raw,
            policy=tool.policy if tool is not None else None,
            trace_id=context.trace_id,
            user_id=context.user_id,
            tenant_id=context.tenant_id,
            round_no=round_no,
        )

    async def dispatch(
        self,
        calls: Sequence[ToolCall],
        snapshot: ToolSnapshot,
        context: ExecutionContext,
        emitter: EventEmitter,
        *,
        round_no: int | None = None,
    ) -> list[GovernedResult]:
        """阶段 3：分发一批工具调用，返回对应的治理结果三件套。

        功能点：
        - 每笔调用先发 tool_execution_start，无论结果是成功、闸门拒绝、预算超限、
          审批未过还是 ABORTED，都会发 tool_execution_end 与之成对；
        - 所有内部路径都产出 RawToolResult，再统一经 ResultGovernor 治理为
          ControlledToolResult 后才写入事件 / 交给 loop 写入模型 Context；
        - 每笔调用先检查中止信号：已中止后不再启动新调用，直接补 ABORTED 回执，
          保证 assistant 的 tool_calls 与 tool 消息始终成对。

        Args:
            calls: 解析成功的工具调用批次。
            snapshot: 本轮工具快照（与模型本轮看到的工具声明一致）。
            context: 带本轮中止信号的执行上下文。
            emitter: 事件发射器。
            round_no: 所属轮次编号（透传给决策审计与治理记录；可空）。

        Returns:
            与 calls 一一对应的 GovernedResult 列表（raw / controlled / record）。
        """
        results: list[GovernedResult] = []
        signal = context.signal
        for call in calls:
            emitter.emit(
                ToolExecutionStart(
                    tool_call_id=call.id,
                    tool_name=call.name,
                    args=dict(call.arguments),
                )
            )
            tool = snapshot.tools.get(call.name)
            try:
                if signal is not None and signal.aborted:
                    # 中止后不再启动新工具，但必须补 ABORTED 回执：
                    # 否则 assistant tool_calls 缺回执，下一轮会被上游拒绝
                    reason = signal.reason or "user"
                    self._audit_decision(
                        call,
                        tool,
                        context,
                        decision_point="gate_check",
                        verdict="block",
                        reason_code="ABORTED",
                        actor="loop",
                        round_no=round_no,
                        detail={"reason": reason},
                        strict=False,
                    )
                    raw = aborted_result(call, tool, reason)
                else:
                    raw = await self._invoke(
                        call, snapshot, context, emitter, round_no=round_no
                    )
            except DecisionAuditError as exc:
                # 决策审计 fail-closed 拦截（功能点）：不能把异常抛穿 dispatch，
                # 否则同批后续调用缺回执、assistant tool_calls 与 tool 消息失配；
                # 这里转为受控错误结果继续分发，被阻断的动作不会执行。
                logger.error(
                    "tool_dispatch_decision_audit_failed tool=%s call_id=%s err=%s",
                    call.name,
                    call.id,
                    exc,
                )
                key = fingerprint(call)
                self._call_failures[key] = self._call_failures.get(key, 0) + 1
                raw = error_result(
                    call,
                    tool,
                    "DECISION_AUDIT_FAILED",
                    "决策审计写入失败，操作已阻断（fail-closed）",
                    retry_scope="never",
                )
            except BaseException:
                # 任务被取消等异常中断：治理一条 ABORTED 收尾事件，
                # 保持 tool_execution_start / end 成对，再把异常原样上抛
                reason = (
                    signal.reason
                    if signal is not None and signal.reason
                    else "cancelled"
                )
                fallback = self._govern(
                    aborted_result(call, tool, reason), tool, context, round_no
                )
                emitter.emit(
                    ToolExecutionEnd(
                        tool_call_id=call.id,
                        tool_name=call.name,
                        result=fallback.controlled,
                        is_error=True,
                        governance=fallback.record,
                    )
                )
                raise
            governed = self._govern(raw, tool, context, round_no)
            emitter.emit(
                ToolExecutionEnd(
                    tool_call_id=call.id,
                    tool_name=call.name,
                    result=governed.controlled,
                    is_error=governed.controlled.is_error,
                    governance=governed.record,
                )
            )
            results.append(governed)
        return results

    async def _invoke(
        self,
        call: ToolCall,
        snapshot: ToolSnapshot,
        context: ExecutionContext,
        emitter: EventEmitter,
        *,
        round_no: int | None = None,
    ) -> RawToolResult:
        """执行一次工具调用；按策略取得审批凭证与用户确认。

        功能点：
        - 审批/确认开始前发 approval_requested，有结果（granted / denied /
          pending）后发 approval_resolved；两者嵌套在 tool_execution_start/end 之间；
        - 中止、同参重试预算、审批/确认裁决均落决策审计；审批/确认放行
          各自产出 decision_id 交给 runtime.invoke 汇总到放行闸门决策，
          再由该闸门决策绑定执行审计；
        - 返回值恒为 RawToolResult，治理由 dispatch 统一完成。

        Args:
            call: 模型发出的工具调用。
            snapshot: 本轮工具快照（查工具定义与策略）。
            context: 带本轮中止信号的执行上下文。
            emitter: 事件发射器。
            round_no: 所属轮次编号（透传给决策审计；可空）。

        Returns:
            原始工具结果；未获放行时返回带 APPROVAL_REQUIRED 或
            CONFIRMATION_REQUIRED 的错误结果；本轮已中止时返回 ABORTED。
        """
        tool = snapshot.tools.get(call.name)
        signal = context.signal
        if signal is not None and signal.aborted:
            self._audit_decision(
                call,
                tool,
                context,
                decision_point="gate_check",
                verdict="block",
                reason_code="ABORTED",
                actor="loop",
                round_no=round_no,
                detail={"reason": signal.reason or "user"},
                strict=False,
            )
            return aborted_result(call, tool, signal.reason or "user")

        # 语义重试预算：同一 (工具, 参数) 反复失败时，再调一次也是同样的结果
        call_fingerprint = fingerprint(call)
        if self._call_failures.get(call_fingerprint, 0) >= self._call_retry_budget:
            self._audit_decision(
                call,
                tool,
                context,
                decision_point="retry_decision",
                verdict="block",
                reason_code="RETRY_BUDGET_EXCEEDED",
                actor="loop",
                round_no=round_no,
                detail={
                    "failures": self._call_failures.get(call_fingerprint, 0),
                    "budget": self._call_retry_budget,
                },
                strict=False,
            )
            return self._budget_exceeded(call, tool)

        approval_decision_id = ""
        confirmation_decision_id = ""
        if tool is not None:
            need_approval = (
                tool.policy.needs_approval
                and call.id not in context.approved_call_ids
            )
            need_confirmation = (
                tool.policy.needs_confirmation
                and call.id not in context.confirmed_call_ids
            )
            # 需要审批/确认前无条件先跑只读预检（闸门 1-5 + 业务预检查）：
            # 参数非法、缺权限或业务规则不通过时直接回错，不触发审批/确认交互。
            # 真正执行时 invoke 会完整重跑，预检通过不代表一定执行。
            if need_approval or need_confirmation:
                rejection = await self._runtime.preflight(snapshot, call, context)
                if rejection is not None:
                    if rejection.is_error and not self._is_aborted(rejection):
                        self._call_failures[call_fingerprint] = (
                            self._call_failures.get(call_fingerprint, 0) + 1
                        )
                    return rejection
            if need_approval or need_confirmation:
                # 预检通过（或无预检）后才进入审批/确认交互：
                # 先宣告请求，再等结果，并根据结果发 approval_resolved
                channels: list[Literal["approval", "confirmation"]] = []
                if need_approval:
                    channels.append("approval")
                if need_confirmation:
                    channels.append("confirmation")
                emitter.emit(
                    ApprovalRequested(
                        tool_call_id=call.id,
                        tool_name=call.name,
                        args=dict(call.arguments),
                        channels=tuple(channels),
                        risk=tool.policy.risk,
                        effect=tool.policy.effect,
                    )
                )
                try:
                    granted = self._grant(call, tool, need_approval, need_confirmation)
                except ApprovalPending:
                    emitter.emit(
                        ApprovalResolved(
                            tool_call_id=call.id,
                            tool_name=call.name,
                            outcome="pending",
                        )
                    )
                    # 功能点：异步审批挂起落决策审计（defer / APPROVAL_PENDING）
                    self._audit_decision(
                        call,
                        tool,
                        context,
                        decision_point=(
                            "approval_decision"
                            if need_approval
                            else "confirmation_decision"
                        ),
                        verdict="defer",
                        reason_code="APPROVAL_PENDING",
                        actor="approval",
                        round_no=round_no,
                        detail={"channels": channels},
                        strict=False,
                    )
                    # 异步审批：请求已落库等待决定；不计入同参重调预算
                    return self._pending(call, tool)
                except BaseException:
                    # 审批方抛异常等中断：按未放行收口事件后原样上抛
                    emitter.emit(
                        ApprovalResolved(
                            tool_call_id=call.id,
                            tool_name=call.name,
                            outcome="denied",
                        )
                    )
                    raise
                if not granted:
                    emitter.emit(
                        ApprovalResolved(
                            tool_call_id=call.id,
                            tool_name=call.name,
                            outcome="denied",
                        )
                    )
                    # 功能点：审批/确认被拒不落"放行"，落 block 决策审计
                    self._audit_decision(
                        call,
                        tool,
                        context,
                        decision_point=(
                            "approval_decision"
                            if need_approval
                            else "confirmation_decision"
                        ),
                        verdict="block",
                        reason_code=(
                            "APPROVAL_REQUIRED"
                            if need_approval
                            else "CONFIRMATION_REQUIRED"
                        ),
                        actor="approval",
                        round_no=round_no,
                        detail={"channels": channels},
                        strict=False,
                    )
                    return self._denied(call, need_approval, tool)
                emitter.emit(
                    ApprovalResolved(
                        tool_call_id=call.id,
                        tool_name=call.name,
                        outcome="granted",
                    )
                )
                # 放行只对这一次调用生效
                if need_approval:
                    context = replace(
                        context,
                        approved_call_ids=context.approved_call_ids | {call.id},
                    )
                    # 功能点：审批放行落 allow 决策（决策 ID 交给 runtime
                    # 汇总到 gate_check 放行决策；高风险工具写失败 fail-closed
                    # 上抛 DecisionAuditError，由 dispatch 转为受控错误回执）
                    approval_decision_id = self._audit_decision(
                        call,
                        tool,
                        context,
                        decision_point="approval_decision",
                        verdict="allow",
                        reason_code="APPROVED",
                        actor="approval",
                        round_no=round_no,
                        detail={"channels": channels},
                    )
                if need_confirmation:
                    context = replace(
                        context,
                        confirmed_call_ids=context.confirmed_call_ids | {call.id},
                    )
                    # 功能点：确认放行单独落证，不覆盖审批决策 ID
                    confirmation_decision_id = self._audit_decision(
                        call,
                        tool,
                        context,
                        decision_point="confirmation_decision",
                        verdict="allow",
                        reason_code="CONFIRMED",
                        actor="approval",
                        round_no=round_no,
                        detail={"channels": channels},
                    )

        result = await self._runtime.invoke(
            snapshot,
            call,
            context,
            approval_decision_id=approval_decision_id,
            confirmation_decision_id=confirmation_decision_id,
        )
        if result.is_error and not self._is_aborted(result):
            # ABORTED 是用户中断而不是工具失败，不计入同参重调预算
            self._call_failures[call_fingerprint] = (
                self._call_failures.get(call_fingerprint, 0) + 1
            )
        return result

    @staticmethod
    def _is_aborted(result: RawToolResult) -> bool:
        """结果是否为本轮中止产生的 ABORTED。"""
        return result.error is not None and result.error.code == "ABORTED"

    def _budget_exceeded(
        self, call: ToolCall, tool: ToolDefinition | None
    ) -> RawToolResult:
        """同参重调预算用尽：不再执行，直接告诉模型别再试了。

        功能点：产出 RETRY_BUDGET_EXCEEDED 原始错误（retry_scope="new_args"，
        引导模型换参数），后续统一经 ResultGovernor 治理为受控信封。

        Args:
            call: 模型发出的工具调用。
            tool: 工具定义（可为 None）。

        Returns:
            RETRY_BUDGET_EXCEEDED 的 RawToolResult。
        """
        message = (
            f"同一调用已失败 {self._call_retry_budget} 次，不再重复执行：{call.name}。"
            "请换一种问法或直接给出结论。"
        )
        return error_result(
            call,
            tool,
            "RETRY_BUDGET_EXCEEDED",
            message,
            retry_scope="new_args",
        )

    def _grant(
        self,
        call: ToolCall,
        tool: ToolDefinition,
        need_approval: bool,
        need_confirmation: bool,
    ) -> bool:
        """向审批方与用户取得放行。

        审批与确认是两条独立通道：
        - 两者是同一个交互 gate（同步 CLI）时，一次点头同时满足两条通道；
        - 两者是不同对象（例如异步审批器 + 用户确认）时，必须各自通过，
          不允许审批顶替确认；
        - 只提供了一方回调（未提供另一方）时，由该回调作为单一 gate 同时满足。

        Args:
            call: 模型发出的工具调用。
            tool: 工具定义。
            need_approval: 是否需要审批凭证。
            need_confirmation: 是否需要用户确认。

        Returns:
            True 表示放行。
        """
        if need_approval and need_confirmation:
            if self._approver is not None and self._confirmer is not None:
                if self._approver is self._confirmer:
                    return bool(self._approver(call, tool))
                return bool(self._approver(call, tool)) and bool(
                    self._confirmer(call, tool)
                )
            gate = self._approver or self._confirmer
            return gate is not None and bool(gate(call, tool))
        if need_approval:
            return self._approver is not None and bool(self._approver(call, tool))
        if need_confirmation:
            return self._confirmer is not None and bool(self._confirmer(call, tool))
        return True

    def _pending(
        self, call: ToolCall, tool: ToolDefinition | None
    ) -> RawToolResult:
        """构造"审批等待中"的原始结果（异步审批场景）。

        功能点：产出 APPROVAL_PENDING（retry_scope="after_recovery"）原始错误，
        审批决定落地后模型可重试。
        """
        message = (
            f"操作已提交审批，等待决定后重试；本次不执行：{call.name}。"
        )
        return error_result(
            call,
            tool,
            "APPROVAL_PENDING",
            message,
            retry_scope="after_recovery",
        )

    def _denied(
        self, call: ToolCall, need_approval: bool, tool: ToolDefinition | None
    ) -> RawToolResult:
        """构造"未获放行"的原始结果，让模型知道自己该改口。

        功能点：产出 APPROVAL_REQUIRED / CONFIRMATION_REQUIRED 原始错误
        （retry_scope="never"），后续统一经 ResultGovernor 治理为受控信封。
        """
        if need_approval:
            code = "APPROVAL_REQUIRED"
            message = "操作未获审批凭证，已取消执行"
        else:
            code = "CONFIRMATION_REQUIRED"
            message = "操作未获用户确认，已取消执行"
        return error_result(call, tool, code, message)
