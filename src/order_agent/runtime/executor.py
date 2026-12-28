"""工具执行运行时：八道闸门 + 业务预检查 + 有限重试 + 双审计接入。

一次工具调用必须依次通过八道闸门，任何一道不过就短路返回错误结果：

1. TOOL_NOT_FOUND        工具不在本次快照里
2. TOOL_DENIED           工具被策略显式拉黑
3. TOOL_DISABLED         工具已被关掉（读实时开关，防 TOCTOU）
4. INVALID_ARGUMENT      入参不满足契约
5. PERMISSION_DENIED     缺少所需权限（RBAC）
   ── 业务预检查（仅当工具声明 precheck 时执行，必须返回 None 才通过）──
6. APPROVAL_REQUIRED     缺少一次性人工审批凭证
7. CONFIRMATION_REQUIRED 缺少用户当场确认记录
8. DEPENDENCY_UNAVAILABLE 前置依赖不健康

业务预检查放在 RBAC 之后、审批/确认之前：既避免越权探测业务状态，
也避免对必然失败的调用发起人工审批或消费一次性凭证；预检查失败
（含抛异常、返回非 None）一律 fail-closed，handler 不会执行。

通过闸门后进入执行阶段：只有「同参可重试」的错误才重试，
且要求工具幂等（policy.idempotent）；非幂等的写操作永远只执行一次。

中止与超时：handler 以独立任务运行，与中止信号、超时竞速。
- 本轮中止（context.signal 触发）：中止 handler 任务，宽限期内等它收尾，
  返回 ABORTED（不可重试）；
- 超时：同样取消 handler 任务并返回 TIMEOUT；
- 宽限期（abort_grace_s）到了仍不配合的 handler 不再等待，不拖住调用方。

结果与审计（功能点：Raw 唯一生产者 + 决策审计 + 执行审计）：
- 所有出口只产出 :class:`RawToolResult`，**禁止直接进入模型 Context**，
  必须再由 ``ResultGovernor`` 治理为受控结果（模型可见）；
- **决策审计**（同步可拦截）：闸门拦截、参数校验、权限校验、业务预检查、
  审批/确认凭证核验、自动重试、最终放行（ALLOWED）等每个判断点都经
  ``DecisionAuditor.emit`` 同步落证；高风险/副作用工具的放行与重试写失败
  会抛 ``DecisionAuditError``（fail-closed：没有凭证就不执行）；
  拦截类（block）决策已生效，留痕失败只告警不回滚拦截；
- **执行审计**（只读广播）：每次实际尝试（含重试）生成 execution_id，
  开始写 phase=start、结束写 phase=end（耗时、原始摘要、错误码、
  retry_scope、副作用标记）；写失败只记日志/进补偿队列，绝不改变执行结果。

约束：prepare 阶段只有判定与返回，不做执行；本文件不按 source 分支。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from ..abort import ABORT_GRACE_S, AbortSignal, abort_task_and_wait
from ..approvals.digest import args_digest
from ..approvals.store import ApprovalStore
from ..audit.contracts import (
    AuditActor,
    DecisionAuditError,
    DecisionPoint,
    DecisionVerdict,
    ExecutionStatus,
)
from ..audit.decision import DecisionAuditor
from ..audit.execution import ExecutionAuditor
from ..trace.contracts import TraceSink
from .contracts import (
    ExecutionContext,
    RetryScope,
    ToolBusinessError,
    ToolCall,
)
from .registry import ToolDefinition, ToolSnapshot
from .results import RawToolResult, aborted_result, error_result, ok_result

logger = logging.getLogger(__name__)


def _raw_summary(raw: RawToolResult) -> tuple[str | None, str, int]:
    """序列化原始结果并算摘要/字符数（功能点：执行审计 raw_digest/raw_size 口径）。

    口径与 ResultGovernor 治理前摘要保持一致（sort_keys + ensure_ascii=False +
    default=str）；极端情况下无法序列化时返回 (None, "", 0)，不打断执行。

    Args:
        raw: 原始工具结果。

    Returns:
        (原始负载文本或 None, sha256 十六进制摘要, 字符数)。
    """
    try:
        source: Any = (
            raw.error.model_dump() if raw.is_error and raw.error is not None else raw.payload
        )
        text = json.dumps(source, ensure_ascii=False, sort_keys=True, default=str)
    except Exception:  # noqa: BLE001 - 摘要只用于审计，失败不能影响执行
        return None, "", 0
    return text, hashlib.sha256(text.encode("utf-8")).hexdigest(), len(text)


@dataclass(frozen=True)
class _ValidatedCall:
    """通过闸门 1-5 与业务预检查后的调用。"""

    tool: ToolDefinition
    params: Mapping[str, Any]


@dataclass(frozen=True)
class _Prepared:
    """通过全部闸门后的待执行调用。"""

    tool: ToolDefinition
    params: Mapping[str, Any]


class ToolRuntime:
    """工具执行运行时：先过闸门，再执行（功能点：闸门判定 + 双审计 + 有限重试）。"""

    def __init__(
        self,
        enabled: MutableMapping[str, bool],
        healthy_dependencies: set[str],
        approval_store: ApprovalStore | None = None,
        abort_grace_s: float = ABORT_GRACE_S,
        *,
        decision_auditor: DecisionAuditor | None = None,
        execution_auditor: ExecutionAuditor | None = None,
        trace: TraceSink | None = None,
    ) -> None:
        """初始化运行时。

        Args:
            enabled: 工具名 -> 是否启用。**存引用、不拷贝**：
                快照生成之后再把某个工具关掉，这里依然能立刻拦下（TOCTOU 防护）。
            healthy_dependencies: 当前健康的前置依赖名集合。**存引用**，
                可在运行时增删。
            approval_store: 审批存储；非空时闸门 6/7 改为在库内原子消费凭证
                （防重放 / 防篡改），不再信任内存 call_id 集合。
            abort_grace_s: 中止/超时后等待 handler 收尾的宽限期（秒），
                必须为正数；超过后不再等待不配合的 handler。
            decision_auditor: 决策审计器（功能点：闸门/重试/放行判断的同步落证）；
                未传时创建默认实例（无 sink，仅 trace）。
            execution_auditor: 执行审计器（功能点：执行尝试生命周期只读落证）；
                未传时创建默认实例。
            trace: trace 落点；仅在未显式传入 decision_auditor / execution_auditor
                时用于装配它们的默认实例（span 由审计器统一打）。

        Raises:
            ValueError: abort_grace_s 非正数。
        """
        if abort_grace_s <= 0:
            raise ValueError(
                f"abort_grace_s must be positive, got {abort_grace_s}"
            )
        self._enabled = enabled
        self._healthy_dependencies = healthy_dependencies
        self._approval_store = approval_store
        self._abort_grace_s = abort_grace_s
        # 双审计：决策审计同步可拦截；执行审计只读广播（默认实例无 sink 仅打 trace）
        self._decision_auditor = decision_auditor or DecisionAuditor(trace=trace)
        self._execution_auditor = execution_auditor or ExecutionAuditor(trace=trace)

    def set_tool_enabled(self, name: str, enabled: bool) -> None:
        """运行时开关一个工具。

        闸门 3 读的就是这份实时引用，所以这里一改，下一次调用立刻被拦下。

        Args:
            name: 工具名。
            enabled: 是否启用。
        """
        self._enabled[name] = enabled

    def set_dependency_healthy(self, dependency: str, healthy: bool) -> None:
        """运行时调整一个前置依赖的健康状态。

        Args:
            dependency: 依赖名。
            healthy: 是否健康。
        """
        if healthy:
            self._healthy_dependencies.add(dependency)
        else:
            self._healthy_dependencies.discard(dependency)

    async def preflight(
        self,
        snapshot: ToolSnapshot,
        call: ToolCall,
        context: ExecutionContext,
    ) -> RawToolResult | None:
        """只读预检：只跑闸门 1-5 与业务预检查。

        供 AgentLoop 在请求人工审批/用户确认前调用：参数非法、缺权限或
        业务预检查失败时直接返回错误结果，不触发审批交互。
        不检查审批/确认/依赖，不消费凭证，不执行 handler；
        真正执行前 ``invoke`` 会完整重跑所有闸门与预检查（防 TOCTOU）。

        Args:
            snapshot: 本次执行可见的工具快照。
            call: 模型发出的工具调用。
            context: 执行上下文。

        Returns:
            预检通过返回 None；否则返回错误形态的 RawToolResult。
        """
        signal = context.signal
        if signal is not None and signal.aborted:
            return self._aborted(call, snapshot.tools.get(call.name), signal, context)
        outcome = await self._check_access(snapshot, call, context)
        if isinstance(outcome, RawToolResult):
            return outcome
        if signal is not None and signal.aborted:
            return self._aborted(call, outcome.tool, signal, context)
        return None

    async def invoke(
        self,
        snapshot: ToolSnapshot,
        call: ToolCall,
        context: ExecutionContext,
        *,
        approval_decision_id: str = "",
        confirmation_decision_id: str = "",
    ) -> RawToolResult:
        """执行一次工具调用。

        功能点：执行前始终补落一条 gate_check / allow（ALLOWED）决策作为
        唯一授权凭证，并汇总外部审批/确认放行决策 ID 与库内凭证引用，
        执行审计绑定这条 gate 决策。

        Args:
            snapshot: 本次执行可见的工具快照。
            call: LLM 发出的工具调用。
            context: 执行上下文。
            approval_decision_id: 外部已落的审批放行决策 ID（可空）。
            confirmation_decision_id: 外部已落的确认放行决策 ID（可空）。

        Returns:
            闸门拦截时返回错误形态的 RawToolResult；
            全部通过时进入执行阶段，返回执行结果（RawToolResult）。
        """
        signal = context.signal
        if signal is not None and signal.aborted:
            return self._aborted(call, snapshot.tools.get(call.name), signal, context)
        prepared = await self._prepare(snapshot, call, context)
        if isinstance(prepared, RawToolResult):
            return prepared
        # 中止发生在闸门判定与凭证消费之间：在消费前短路，
        # 避免白白吃掉一次性的审批/确认凭证
        if signal is not None and signal.aborted:
            return self._aborted(call, prepared.tool, signal, context)
        # 闸门 6/7 的凭证核验：配置了审批存储时，执行前一刻原子消费库内凭证
        rejection, credential_refs = await self._consume_credentials(
            prepared, call, context
        )
        if rejection is not None:
            return rejection
        # 授权决策（功能点：执行前最后一次放行判断落证；高风险审计写失败 fail-closed）
        policy = prepared.tool.policy
        approval_ref = credential_refs.get("approval_ref", "")
        confirmation_ref = credential_refs.get("confirmation_ref", "")
        detail: dict[str, Any] = {
            "approved": policy.needs_approval,
            "confirmed": policy.needs_confirmation,
            "approval_decision_id": approval_decision_id,
            "confirmation_decision_id": confirmation_decision_id,
        }
        if approval_ref:
            detail["approval_ref"] = approval_ref
        if confirmation_ref:
            detail["confirmation_ref"] = confirmation_ref
        authorized_decision_id = self._audit_decision(
            call,
            prepared.tool,
            context,
            decision_point="gate_check",
            verdict="allow",
            reason_code="ALLOWED",
            actor="gate",
            approval_ref=approval_ref,
            detail=detail,
        )
        return await self._execute(
            prepared, call, context, decision_id=authorized_decision_id
        )

    def _audit_decision(
        self,
        call: ToolCall,
        tool: ToolDefinition | None,
        context: ExecutionContext,
        *,
        decision_point: DecisionPoint,
        verdict: DecisionVerdict,
        reason_code: str,
        actor: AuditActor = "gate",
        approval_ref: str = "",
        detail: dict[str, Any] | None = None,
    ) -> str:
        """落一条工具域决策审计并返回 decision_id（功能点：工具判断点统一落证）。

        自动带上调用与工具策略元数据（tool_call_id / tool_version / source /
        risk / effect / audit_level）和参数摘要。高风险或带副作用工具写失败时
        会抛 ``DecisionAuditError``（fail-closed），放行（allow）与重试（retry）
        的调用方不捕获该异常，从而阻断动作。

        Returns:
            决策审计记录的 decision_id。
        """
        policy = tool.policy if tool is not None else None
        record = self._decision_auditor.emit(
            decision_point=decision_point,
            actor=actor,
            verdict=verdict,
            trace_id=context.trace_id,
            round_no=context.round_no,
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
            approval_ref=approval_ref,
            detail=detail,
        )
        return record.decision_id

    def _audit_block(
        self,
        call: ToolCall,
        tool: ToolDefinition | None,
        context: ExecutionContext,
        *,
        decision_point: DecisionPoint,
        reason_code: str,
        actor: AuditActor = "gate",
        approval_ref: str = "",
        detail: dict[str, Any] | None = None,
    ) -> None:
        """拦截类决策审计（功能点：block 已生效，留痕失败只告警不回滚拦截）。

        block 决策本身已经是 fail-closed 结果（动作不会发生）；若审计存储抖动
        导致写失败，这里降级为错误日志，保证拒绝路径不被异常打断。
        """
        try:
            self._audit_decision(
                call,
                tool,
                context,
                decision_point=decision_point,
                verdict="block",
                reason_code=reason_code,
                actor=actor,
                approval_ref=approval_ref,
                detail=detail,
            )
        except DecisionAuditError as exc:
            logger.error(
                "decision_audit_block_failed point=%s call_id=%s code=%s err=%s",
                decision_point,
                call.id,
                reason_code,
                exc,
            )

    async def _consume_credentials(
        self,
        prepared: _Prepared,
        call: ToolCall,
        context: ExecutionContext,
    ) -> tuple[RawToolResult | None, dict[str, str]]:
        """闸门 6/7（存储模式）：原子消费审批/确认凭证。

        凭证绑定键是 (tool_name, args_digest, channel, user_id, tenant_id,
        trace_id) 而不是 call_id：模型换 call_id 重调同参也只会匹配同一张凭证
        （消费后即失效）；换参数或换用户/租户/会话都会不命中。

        审计（功能点）：消费失败落对应通道 block；消费成功不再单独落 allow，
        而是把审批/确认记录 ID 汇总给 invoke 的唯一 gate_check 放行决策，
        避免同一授权链路出现重复 allow 且释放绑定漂移。

        Returns:
            (拒绝结果或 None, 已消费凭证引用字典)。未配置存储时
            返回 (None, {})；凭证不齐时返回 (错误结果, {})。
        """
        store = self._approval_store
        if store is None:
            return None, {}
        tool = prepared.tool
        policy = tool.policy
        digest = args_digest(call.arguments)
        refs: dict[str, str] = {}

        if policy.needs_approval:
            result = store.consume(
                tool_name=tool.name,
                args_digest=digest,
                channel="approval",
                tool_call_id=call.id,
                user_id=context.user_id,
                tenant_id=context.tenant_id,
                trace_id=context.trace_id,
            )
            if not result.ok:
                return (
                    self._reject(
                        call,
                        tool,
                        context,
                        decision_point="approval_decision",
                        code="APPROVAL_REQUIRED",
                        message=f"工具需要人工审批凭证: {tool.name}",
                        detail={"consume_reason": result.reason},
                    ),
                    {},
                )
            if result.record is not None:
                refs["approval_ref"] = result.record.id

        if policy.needs_confirmation:
            result = store.consume(
                tool_name=tool.name,
                args_digest=digest,
                channel="confirmation",
                tool_call_id=call.id,
                user_id=context.user_id,
                tenant_id=context.tenant_id,
                trace_id=context.trace_id,
            )
            if not result.ok:
                return (
                    self._reject(
                        call,
                        tool,
                        context,
                        decision_point="confirmation_decision",
                        code="CONFIRMATION_REQUIRED",
                        message=f"工具需要用户确认: {tool.name}",
                        detail={"consume_reason": result.reason},
                    ),
                    {},
                )
            if result.record is not None:
                refs["confirmation_ref"] = result.record.id

        return None, refs

    async def _check_access(
        self,
        snapshot: ToolSnapshot,
        call: ToolCall,
        context: ExecutionContext,
    ) -> _ValidatedCall | RawToolResult:
        """闸门 1-5 + 业务预检查：判定阶段，不产生业务副作用。

        每个拦截点都先落对应决策审计（gate_check / argument_validation /
        permission_check / business_precheck 的 block 决策）再返回错误结果。
        """
        # 闸门 1：工具是否在本次快照里
        if call.name not in snapshot.tools:
            return self._reject(
                call,
                None,
                context,
                decision_point="gate_check",
                code="TOOL_NOT_FOUND",
                message=f"工具不存在: {call.name}",
            )
        tool = snapshot.tools[call.name]
        policy = tool.policy

        # 闸门 2：策略是否显式拉黑（优先级高于一切）
        if policy.denied:
            return self._reject(
                call,
                tool,
                context,
                decision_point="gate_check",
                code="TOOL_DENIED",
                message=f"工具被策略拉黑: {tool.name}",
            )

        # 闸门 3：开关是否仍然打开（读实时引用，防 TOCTOU）
        if not self._enabled.get(tool.name, True):
            return self._reject(
                call,
                tool,
                context,
                decision_point="gate_check",
                code="TOOL_DISABLED",
                message=f"工具已被禁用: {tool.name}",
            )

        # 闸门 4：入参是否满足契约
        try:
            validated = tool.input_model.model_validate(call.arguments)
        except ValidationError as exc:
            return self._reject(
                call,
                tool,
                context,
                decision_point="argument_validation",
                code="INVALID_ARGUMENT",
                message=f"工具入参校验失败: {tool.name}",
                details={"validation_errors": exc.error_count()},
                retry_scope="new_args",
                detail={"validation_errors": exc.error_count()},
            )

        # 闸门 5：是否具备所需权限（RBAC）
        if policy.permission not in context.permissions:
            return self._reject(
                call,
                tool,
                context,
                decision_point="permission_check",
                code="PERMISSION_DENIED",
                message=f"缺少权限: {policy.permission}",
                detail={"required_permission": policy.permission},
            )

        params = validated.model_dump()

        # 业务预检查：必须在 RBAC 之后、审批/确认之前执行。
        rejection = await self._run_precheck(call, tool, params, context)
        if rejection is not None:
            return rejection

        return _ValidatedCall(tool=tool, params=params)

    async def _run_precheck(
        self,
        call: ToolCall,
        tool: ToolDefinition,
        params: Mapping[str, Any],
        context: ExecutionContext,
    ) -> RawToolResult | None:
        """执行业务预检查；未声明、通过返回 None，失败一律 fail-closed。

        审计（功能点）：业务拒绝/异常/非法返回都落 business_precheck 的
        block 决策后再返回错误结果。
        """
        precheck = tool.precheck
        if precheck is None:
            return None
        try:
            outcome = await precheck(params, context)
        except ToolBusinessError as exc:
            logger.warning(
                "tool_precheck_rejected tool=%s call_id=%s code=%s scope=%s",
                tool.name,
                call.id,
                exc.code,
                exc.retry_scope,
            )
            return self._reject(
                call,
                tool,
                context,
                decision_point="business_precheck",
                code=exc.code,
                message=exc.message,
                retry_scope=exc.retry_scope,
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception(
                "tool_precheck_failed tool=%s call_id=%s",
                tool.name,
                call.id,
            )
            return self._reject(
                call,
                tool,
                context,
                decision_point="business_precheck",
                code="PRECHECK_FAILED",
                message=f"工具业务预检查异常: {tool.name}",
            )
        if outcome is not None:
            logger.warning(
                "tool_precheck_invalid_result tool=%s call_id=%s",
                tool.name,
                call.id,
            )
            return self._reject(
                call,
                tool,
                context,
                decision_point="business_precheck",
                code="PRECHECK_FAILED",
                message=f"工具业务预检查未返回 None: {tool.name}",
            )
        return None

    async def _prepare(
        self,
        snapshot: ToolSnapshot,
        call: ToolCall,
        context: ExecutionContext,
    ) -> _Prepared | RawToolResult:
        """八道闸门 + 业务预检查：判定 + return，无业务副作用。

        Returns:
            全部通过时返回待执行调用；被拦截时返回错误形态的 RawToolResult。
        """
        outcome = await self._check_access(snapshot, call, context)
        if isinstance(outcome, RawToolResult):
            return outcome
        tool = outcome.tool
        policy = tool.policy

        # 闸门 6/7：内存凭证模式（未配置审批存储时）。
        # 配置了审批存储时，凭证在执行前一刻由 _consume_credentials 原子消费。
        if self._approval_store is None:
            # 闸门 6：需要审批的工具必须持有一次性人工审批凭证
            if policy.needs_approval and call.id not in context.approved_call_ids:
                return self._reject(
                    call,
                    tool,
                    context,
                    decision_point="approval_decision",
                    code="APPROVAL_REQUIRED",
                    message=f"工具需要人工审批凭证: {tool.name}",
                )

            # 闸门 7：需要用户确认的工具必须持有确认记录
            if policy.needs_confirmation and call.id not in context.confirmed_call_ids:
                return self._reject(
                    call,
                    tool,
                    context,
                    decision_point="confirmation_decision",
                    code="CONFIRMATION_REQUIRED",
                    message=f"工具需要用户确认: {tool.name}",
                )

        # 闸门 8：前置依赖是否健康
        missing = [
            dep for dep in policy.dependencies if dep not in self._healthy_dependencies
        ]
        if missing:
            return self._reject(
                call,
                tool,
                context,
                decision_point="gate_check",
                code="DEPENDENCY_UNAVAILABLE",
                message=f"依赖不可用: {', '.join(missing)}",
                details={"missing_dependencies": missing},
                retry_scope="after_recovery",
                detail={"missing_dependencies": missing},
            )

        return _Prepared(tool=tool, params=outcome.params)

    async def _execute(
        self,
        prepared: _Prepared,
        call: ToolCall,
        context: ExecutionContext,
        *,
        decision_id: str,
    ) -> RawToolResult:
        """执行阶段：有限重试循环。

        只有「同参可重试」的错误才重试，且要求工具幂等——
        非幂等的写操作（effect=write/commit）超时也绝不自动重放。

        审计（功能点）：每次自动重试前落 retry_decision / retry 决策
        （detail 带 attempt_no 与 delay_s）；重试窗口内工具被禁用落
        gate_check / block（TOOL_DISABLED）。

        Args:
            prepared: 通过全部闸门后的待执行调用。
            call: 原始工具调用。
            context: 执行上下文。
            decision_id: 授权本次执行的决策审计 ID（绑定到每次执行尝试）。

        Returns:
            成功时 is_error=False 的原始结果；失败时为带错误的原始结果。
        """
        policy = prepared.tool.policy
        signal = context.signal
        result = await self._attempt(
            prepared, call, context, decision_id=decision_id, attempt_no=1
        )

        for retry_no in range(policy.max_retries):
            if not result.is_error:
                return result
            error = result.error
            if error is None or error.retry_scope != "same_args":
                return result
            if not policy.retry_eligible:
                return result
            # 退避前已中止：不再发起下一次尝试
            if signal is not None and signal.aborted:
                return self._aborted(call, prepared.tool, signal, context)

            # 重试前重查闸门 3：退避窗口里工具可能被禁用，
            # 禁用要"立即生效"，不能因为在重试就绕过。
            if not self._enabled.get(prepared.tool.name, True):
                return self._reject(
                    call,
                    prepared.tool,
                    context,
                    decision_point="gate_check",
                    code="TOOL_DISABLED",
                    message=f"工具已被禁用: {prepared.tool.name}",
                )

            delay = policy.retry_backoff_s * (2**retry_no)
            logger.warning(
                "tool_retry tool=%s call_id=%s attempt=%d delay=%.2fs",
                prepared.tool.name,
                call.id,
                retry_no + 1,
                delay,
            )
            # 重试决策审计（功能点：先落证再退避；高风险工具写失败 fail-closed 阻断重试）
            self._audit_decision(
                call,
                prepared.tool,
                context,
                decision_point="retry_decision",
                verdict="retry",
                reason_code="SAME_ARGS_RETRY",
                actor="gate",
                detail={"attempt_no": retry_no + 2, "delay_s": delay},
            )
            if not await self._sleep_or_abort(delay, signal):
                return self._aborted(call, prepared.tool, signal, context)
            result = await self._attempt(
                prepared,
                call,
                context,
                decision_id=decision_id,
                attempt_no=retry_no + 2,
            )

        return result

    async def _attempt(
        self,
        prepared: _Prepared,
        call: ToolCall,
        context: ExecutionContext,
        *,
        decision_id: str,
        attempt_no: int,
    ) -> RawToolResult:
        """单次执行：调用 handler，校验出参，产出原始结果。

        handler 以独立任务运行，与中止信号、超时竞速：
        - 中止信号先到：取消 handler 任务，宽限期内等它收尾，返回 ABORTED；
        - 超时先到：取消 handler 任务，宽限期内等它收尾，返回 TIMEOUT；
        - 外层取消（当前任务被 cancel）：取消 handler 并等待清理后原样上抛。

        审计（功能点）：每次实际尝试（含重试）开始时写执行审计 phase=start
        （绑定授权 decision_id 与 attempt_no），任一出口写 phase=end
        （status / duration_ms / raw_digest / raw_size / error_code /
        retry_scope / side_effect）；执行审计只读，失败不影响执行结果。

        Args:
            prepared: 通过全部闸门后的待执行调用。
            call: 原始工具调用。
            context: 执行上下文。
            decision_id: 授权本次执行的决策审计 ID。
            attempt_no: 第几次尝试（从 1 开始）。

        Returns:
            成功时 is_error=False 的原始结果；失败/超时/中止时为带错误的原始结果。
        """
        tool = prepared.tool
        policy = tool.policy
        signal = context.signal

        # 启动即已中止：handler 根本不运行（也不写执行审计 start）
        if signal is not None and signal.aborted:
            return self._aborted(call, tool, signal, context)

        # 执行审计 start（功能点：绑定授权决策，记录尝试序号与参数摘要）
        execution_id = self._execution_auditor.start(
            decision_id=decision_id,
            trace_id=context.trace_id,
            round_no=context.round_no,
            user_id=context.user_id,
            tenant_id=context.tenant_id,
            tool_call_id=call.id,
            tool_name=tool.name,
            tool_version=tool.version,
            source=tool.source,
            risk=policy.risk,
            effect=policy.effect,
            audit_level=policy.audit_level,
            attempt_no=attempt_no,
            args=call.arguments,
        )
        started = time.perf_counter()

        def end_only(
            status: ExecutionStatus,
            *,
            error_code: str = "",
            retry_scope: str = "",
            raw_payload: str | None = None,
            raw_digest: str = "",
            raw_size: int = 0,
            detail: dict[str, Any] | None = None,
        ) -> int:
            """只写执行审计 end 并返回耗时（功能点：无结果对象的出口收尾）。"""
            duration_ms = int((time.perf_counter() - started) * 1000)
            merged_detail: dict[str, Any] = {
                "attempt_no": attempt_no,
                "outcome": status,
            }
            if detail:
                merged_detail.update(detail)
            self._execution_auditor.end(
                execution_id,
                status=status,
                duration_ms=duration_ms,
                raw_digest=raw_digest,
                raw_size=raw_size,
                error_code=error_code,
                retry_scope=retry_scope,
                raw_payload=raw_payload,
                detail=merged_detail,
            )
            return duration_ms

        def finish(raw: RawToolResult, status: ExecutionStatus) -> RawToolResult:
            """统一结果出口收尾（功能点：回填耗时 + 执行审计 end 落证）。"""
            raw_text, raw_digest, raw_size = _raw_summary(raw)
            error = raw.error
            duration_ms = end_only(
                status,
                error_code=error.code if error is not None else "",
                retry_scope=error.retry_scope if error is not None else "",
                raw_payload=raw_text,
                raw_digest=raw_digest,
                raw_size=raw_size,
            )
            return raw.model_copy(update={"duration_ms": duration_ms})

        handler_task = asyncio.ensure_future(tool.handler(prepared.params, context))
        abort_waiter: asyncio.Task[None] | None = None
        wait_tasks: set[asyncio.Task[Any]] = {handler_task}
        if signal is not None:
            abort_waiter = asyncio.ensure_future(signal.wait())
            wait_tasks.add(abort_waiter)

        try:
            done, _pending = await asyncio.wait(
                wait_tasks,
                timeout=policy.timeout_s,
                return_when=asyncio.FIRST_COMPLETED,
            )
        except asyncio.CancelledError:
            # 外层取消（上层任务被 cancel）：先取消 handler 并给宽限期清理，
            # 然后原样上抛，不把 CancelledError 吞成普通错误结果
            logger.warning("tool_cancelled tool=%s call_id=%s", tool.name, call.id)
            if abort_waiter is not None:
                abort_waiter.cancel()
            await abort_task_and_wait(handler_task, self._abort_grace_s)
            # 执行审计：外层取消也必须收尾（aborted）
            end_only(
                "aborted",
                error_code="CANCELLED",
                detail={"outcome": "cancelled"},
            )
            raise
        finally:
            if abort_waiter is not None and not abort_waiter.done():
                abort_waiter.cancel()

        if handler_task in done:
            # handler 先完成（或与中止同时完成）：按正常结果处理
            try:
                raw = handler_task.result()
            except ToolBusinessError as exc:
                # 业务失败：保留原始 code / message / retry_scope
                return finish(
                    error_result(
                        call,
                        tool,
                        exc.code,
                        exc.message,
                        retry_scope=exc.retry_scope,
                    ),
                    "error",
                )
            except asyncio.CancelledError:
                # handler 自己在检查点抛出 CancelledError：本轮已中止按 ABORTED 返回，
                # 否则必须往上传播，不能被当成普通失败吞掉
                if signal is not None and signal.aborted:
                    return finish(
                        self._aborted(call, tool, signal, context), "aborted"
                    )
                logger.warning(
                    "tool_cancelled tool=%s call_id=%s", tool.name, call.id
                )
                end_only(
                    "aborted",
                    error_code="CANCELLED",
                    detail={"outcome": "cancelled"},
                )
                raise
            except Exception:
                logger.exception(
                    "tool execution failed: tool=%s call_id=%s",
                    tool.name,
                    call.id,
                )
                return finish(
                    error_result(
                        call,
                        tool,
                        "EXECUTION_FAILED",
                        f"工具执行失败: {tool.name}",
                    ),
                    "exception",
                )
        elif abort_waiter is not None and abort_waiter in done:
            # 本轮中止先到：取消 handler 并在宽限期内等它收尾
            logger.warning(
                "tool_aborted tool=%s call_id=%s reason=%s",
                tool.name,
                call.id,
                signal.reason,
            )
            await abort_task_and_wait(handler_task, self._abort_grace_s)
            return finish(self._aborted(call, tool, signal, context), "aborted")
        else:
            # 超时：取消 handler 并在宽限期内等它收尾
            await abort_task_and_wait(handler_task, self._abort_grace_s)
            return finish(
                error_result(
                    call,
                    tool,
                    "TIMEOUT",
                    f"工具执行超时: {tool.name}",
                    retry_scope="same_args",
                ),
                "timeout",
            )

        try:
            output = tool.output_model.model_validate(raw)
        except ValidationError as exc:
            return finish(
                error_result(
                    call,
                    tool,
                    "INVALID_OUTPUT",
                    f"工具返回结果不符合契约: {tool.name}",
                    details={"validation_errors": exc.error_count()},
                ),
                "error",
            )

        logger.info(
            "tool_success tool=%s call_id=%s source=%s version=%s risk=%s",
            tool.name,
            call.id,
            tool.source,
            tool.version,
            policy.risk,
        )
        payload = output.model_dump()
        # 控制面结构化声明（功能点：terminal 工具的成功结果携带完成声明，
        # loop 终止判定只读 RawToolResult.terminal_message/terminal_artifact）
        terminal_message: str | None = None
        terminal_artifact: dict[str, Any] | None = None
        if tool.terminal and isinstance(payload, Mapping):
            terminal_message = str(payload.get("message") or "")
            artifact = payload.get("artifact")
            if isinstance(artifact, dict):
                terminal_artifact = artifact
        return finish(
            ok_result(
                call,
                tool,
                payload,
                terminal_message=terminal_message,
                terminal_artifact=terminal_artifact,
            ),
            "success",
        )

    async def _sleep_or_abort(
        self,
        delay: float,
        signal: AbortSignal | None,
    ) -> bool:
        """退避等待期间感知中止。

        signal 为 None 时保持 ``await asyncio.sleep(delay)``：现有重试测试会
        monkeypatch asyncio.sleep 来断言退避间隔，不能被绕开。

        Args:
            delay: 退避秒数。
            signal: 本轮中止信号；可为 None。

        Returns:
            True 表示睡满，可以进入下一次尝试；False 表示等待期间被中止。
        """
        if signal is None:
            await asyncio.sleep(delay)
            return True
        if signal.aborted:
            return False
        try:
            await asyncio.wait_for(signal.wait(), timeout=delay)
        except TimeoutError:
            return True
        return False

    def _aborted(
        self,
        call: ToolCall,
        tool: ToolDefinition | None,
        signal: AbortSignal,
        context: ExecutionContext,
    ) -> RawToolResult:
        """统一的本轮中止出口（功能点：日志 + block 决策审计 + ABORTED 原始结果）。"""
        reason = signal.reason or "user"
        logger.warning(
            "tool_aborted_runtime tool=%s call_id=%s reason=%s",
            tool.name if tool is not None else call.name,
            call.id,
            reason,
        )
        self._audit_block(
            call,
            tool,
            context,
            decision_point="gate_check",
            reason_code="ABORTED",
            actor="gate",
            detail={"reason": reason},
        )
        return aborted_result(call, tool, reason)

    def _reject(
        self,
        call: ToolCall,
        tool: ToolDefinition | None,
        context: ExecutionContext,
        *,
        decision_point: DecisionPoint,
        code: str,
        message: str,
        retry_scope: RetryScope = "never",
        details: dict[str, Any] | None = None,
        actor: AuditActor = "gate",
        approval_ref: str = "",
        detail: dict[str, Any] | None = None,
    ) -> RawToolResult:
        """闸门拦截统一出口（功能点：先落 block 决策审计，再返回错误原始结果）。

        Args:
            decision_point: 决策点位（gate_check / argument_validation /
                permission_check / business_precheck / approval_decision /
                confirmation_decision）。
            code: 错误码（同时作为决策 reason_code）。
            message: 可读错误描述。
            retry_scope: 重试作用域。
            details: 附加事实（写入 RawToolResult.details）。
            actor: 决策主体（默认 gate）。
            approval_ref: 审批记录引用（可空）。
            detail: 决策 detail 附加字段。

        Returns:
            错误形态的 RawToolResult。
        """
        self._audit_block(
            call,
            tool,
            context,
            decision_point=decision_point,
            reason_code=code,
            actor=actor,
            approval_ref=approval_ref,
            detail=detail,
        )
        return self._error(
            call,
            tool,
            code,
            message,
            details=details,
            retry_scope=retry_scope,
        )

    def _error(
        self,
        call: ToolCall,
        tool: ToolDefinition | None,
        code: str,
        message: str,
        details: dict[str, Any] | None = None,
        retry_scope: RetryScope = "never",
    ) -> RawToolResult:
        """统一的错误出口：构造错误原始结果并记录日志。

        retry_scope 会由 ResultGovernor 写入受控信封，模型据此决定下一步：
        换参数重试、等状态恢复，还是直接放弃。
        """
        logger.warning(
            "tool gate rejected: tool=%s call_id=%s code=%s scope=%s",
            tool.name if tool is not None else call.name,
            call.id,
            code,
            retry_scope,
        )
        return error_result(
            call,
            tool,
            code,
            message,
            retry_scope=retry_scope,
            details=details,
        )
