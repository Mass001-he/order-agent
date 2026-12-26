"""工具调用分发：审批/确认、同参重试预算与结果写回。

从 agent/loop.py 拆出的工具阶段（阶段 3/4）：
- ToolDispatcher.dispatch：逐笔调用发 tool_execution_start/end，执行并返回结果；
- ToolDispatcher._invoke：同参失败计数预算、预检、审批/确认双通道与 runtime.invoke；
- write_tool_results：把参数非法回执与工具结果写回历史（成对发 message 事件）；
- fingerprint：同参重调预算的工具调用指纹。

约束：不依赖 agent.loop，避免循环依赖。
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any, Literal

from ..approvals.contracts import ApprovalPending
from ..llm.contracts import Message
from ..runtime.contracts import (
    ExecutionContext,
    ToolCall,
    ToolError,
    ToolResultMessage,
)
from ..runtime.executor import ToolRuntime, make_aborted_result
from ..runtime.registry import ToolDefinition, ToolSnapshot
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
    invalid: Sequence[dict[str, Any]],
    results: Sequence[ToolResultMessage],
    emitter: EventEmitter,
) -> None:
    """阶段 4：把工具结果写回历史，保持 tool_call 与回执成对。

    每条 tool 消息写入历史时成对发 message_start / message_end。

    Args:
        messages: 对话历史（原地追加）。
        invalid: 参数非法调用的回执消息（已是 provider 的 tool 消息形状）。
        results: 每次工具调用的执行结果。
        emitter: 事件发射器。
    """
    # 参数非法的调用也要回一条 tool 消息，否则下一轮会因缺少回执被拒绝
    for receipt in invalid:
        messages.append(receipt)
        emitter.emit(MessageStart(message=dict(receipt)))
        emitter.emit(MessageEnd(message=dict(receipt)))
    for result in results:
        tool_message = to_provider_tool_message(result)
        messages.append(tool_message)
        emitter.emit(MessageStart(message=dict(tool_message)))
        emitter.emit(MessageEnd(message=dict(tool_message)))


class ToolDispatcher:
    """一次会话内的工具调用分发器。

    持有跨轮次的同参失败计数（指纹 -> 失败次数）；reset() 时清空。
    """

    def __init__(
        self,
        runtime: ToolRuntime,
        *,
        approver: Approver | None = None,
        confirmer: Confirmer | None = None,
        call_retry_budget: int = DEFAULT_CALL_RETRY_BUDGET,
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
        """
        self._runtime = runtime
        self._approver = approver
        self._confirmer = confirmer
        self._call_retry_budget = max(call_retry_budget, 0)
        self._call_failures: dict[str, int] = {}

    def reset(self) -> None:
        """清空同参失败计数（新会话重新算预算）。"""
        self._call_failures.clear()

    async def dispatch(
        self,
        calls: Sequence[ToolCall],
        snapshot: ToolSnapshot,
        context: ExecutionContext,
        emitter: EventEmitter,
    ) -> list[ToolResultMessage]:
        """阶段 3：分发一批工具调用，返回对应的工具结果。

        每笔调用先发 tool_execution_start，无论结果是成功、闸门拒绝、预算超限、
        审批未过还是 ABORTED，都会发 tool_execution_end 与之成对。

        每笔调用先检查中止信号：已中止后不再启动新调用，直接补 ABORTED 回执，
        保证 assistant 的 tool_calls 与 tool 消息始终成对。

        Args:
            calls: 解析成功的工具调用批次。
            snapshot: 本轮工具快照（与模型本轮看到的工具声明一致）。
            context: 带本轮中止信号的执行上下文。
            emitter: 事件发射器。

        Returns:
            与 calls 一一对应的工具结果列表。
        """
        results: list[ToolResultMessage] = []
        signal = context.signal
        for call in calls:
            emitter.emit(
                ToolExecutionStart(
                    tool_call_id=call.id,
                    tool_name=call.name,
                    args=dict(call.arguments),
                )
            )
            try:
                if signal is not None and signal.aborted:
                    # 中止后不再启动新工具，但必须补 ABORTED 回执：
                    # 否则 assistant tool_calls 缺回执，下一轮会被上游拒绝
                    result = make_aborted_result(call, signal.reason or "user")
                else:
                    result = await self._invoke(call, snapshot, context, emitter)
            except BaseException:
                # 任务被取消等异常中断：补一条 ABORTED 收尾事件，
                # 保持 tool_execution_start / end 成对，再把异常原样上抛
                reason = (
                    signal.reason
                    if signal is not None and signal.reason
                    else "cancelled"
                )
                fallback = make_aborted_result(call, reason)
                emitter.emit(
                    ToolExecutionEnd(
                        tool_call_id=call.id,
                        tool_name=call.name,
                        result=fallback,
                        is_error=True,
                    )
                )
                raise
            emitter.emit(
                ToolExecutionEnd(
                    tool_call_id=call.id,
                    tool_name=call.name,
                    result=result,
                    is_error=result.is_error,
                )
            )
            results.append(result)
        return results

    async def _invoke(
        self,
        call: ToolCall,
        snapshot: ToolSnapshot,
        context: ExecutionContext,
        emitter: EventEmitter,
    ) -> ToolResultMessage:
        """执行一次工具调用；按策略取得审批凭证与用户确认。

        审批/确认开始前发 approval_requested，有结果（granted / denied /
        pending）后发 approval_resolved；两者嵌套在 tool_execution_start/end 之间。

        Args:
            call: 模型发出的工具调用。
            snapshot: 本轮工具快照（查工具定义与策略）。
            context: 带本轮中止信号的执行上下文。
            emitter: 事件发射器。

        Returns:
            工具执行结果；未获放行时返回带 APPROVAL_REQUIRED 或
            CONFIRMATION_REQUIRED 的错误结果；本轮已中止时返回 ABORTED。
        """
        tool = snapshot.tools.get(call.name)
        signal = context.signal
        if signal is not None and signal.aborted:
            return make_aborted_result(call, signal.reason or "user")

        # 语义重试预算：同一 (工具, 参数) 反复失败时，再调一次也是同样的结果
        call_fingerprint = fingerprint(call)
        if self._call_failures.get(call_fingerprint, 0) >= self._call_retry_budget:
            return self._budget_exceeded(call)

        if tool is not None:
            need_approval = (
                tool.policy.needs_approval
                and call.id not in context.approved_call_ids
            )
            need_confirmation = (
                tool.policy.needs_confirmation
                and call.id not in context.confirmed_call_ids
            )
            # 声明了业务预检查的工具：先跑只读预检（闸门 1-5 + 预检查），
            # 参数非法、缺权限或业务规则不通过时直接回错，不触发审批/确认交互。
            # 真正执行时 invoke 会完整重跑，预检通过不代表一定执行。
            if (need_approval or need_confirmation) and tool.precheck is not None:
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
                    # 异步审批：请求已落库等待决定；不计入同参重调预算
                    return self._pending(call)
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
                    return self._denied(call, need_approval)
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
                if need_confirmation:
                    context = replace(
                        context,
                        confirmed_call_ids=context.confirmed_call_ids | {call.id},
                    )

        result = await self._runtime.invoke(snapshot, call, context)
        if result.is_error and not self._is_aborted(result):
            # ABORTED 是用户中断而不是工具失败，不计入同参重调预算
            self._call_failures[call_fingerprint] = (
                self._call_failures.get(call_fingerprint, 0) + 1
            )
        return result

    @staticmethod
    def _is_aborted(result: ToolResultMessage) -> bool:
        """结果是否为本轮中止产生的 ABORTED。"""
        return result.error is not None and result.error.code == "ABORTED"

    def _budget_exceeded(self, call: ToolCall) -> ToolResultMessage:
        """同参重调预算用尽：不再执行，直接告诉模型别再试了。

        Args:
            call: 模型发出的工具调用。

        Returns:
            带 RETRY_BUDGET_EXCEEDED 的错误结果。
        """
        message = (
            f"同一调用已失败 {self._call_retry_budget} 次，不再重复执行：{call.name}。"
            "请换一种问法或直接给出结论。"
        )
        return ToolResultMessage(
            tool_call_id=call.id,
            tool_name=call.name,
            content=json.dumps(
                {"code": "RETRY_BUDGET_EXCEEDED", "message": message},
                ensure_ascii=False,
            ),
            is_error=True,
            error=ToolError(code="RETRY_BUDGET_EXCEEDED", message=message),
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

    def _pending(self, call: ToolCall) -> ToolResultMessage:
        """构造"审批等待中"的工具结果（异步审批场景）。"""
        message = (
            f"操作已提交审批，等待决定后重试；本次不执行：{call.name}。"
        )
        return ToolResultMessage(
            tool_call_id=call.id,
            tool_name=call.name,
            content=json.dumps(
                {
                    "code": "APPROVAL_PENDING",
                    "message": message,
                    "retry_scope": "after_recovery",
                },
                ensure_ascii=False,
            ),
            is_error=True,
            error=ToolError(
                code="APPROVAL_PENDING",
                message=message,
                retry_scope="after_recovery",
            ),
        )

    def _denied(self, call: ToolCall, need_approval: bool) -> ToolResultMessage:
        """构造"未获放行"的工具结果，让模型知道自己该改口。"""
        if need_approval:
            code = "APPROVAL_REQUIRED"
            message = "操作未获审批凭证，已取消执行"
        else:
            code = "CONFIRMATION_REQUIRED"
            message = "操作未获用户确认，已取消执行"
        return ToolResultMessage(
            tool_call_id=call.id,
            tool_name=call.name,
            content=json.dumps(
                {"code": code, "message": message},
                ensure_ascii=False,
            ),
            is_error=True,
            error=ToolError(code=code, message=message),
        )
