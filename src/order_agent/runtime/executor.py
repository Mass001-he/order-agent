"""工具执行运行时：八道闸门 + 业务预检查 + 有限重试。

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

约束：prepare 阶段只有判定与返回，不做执行；本文件不按 source 分支。
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import MutableMapping
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from ..approvals.digest import args_digest
from ..approvals.store import ApprovalStore
from ..abort import ABORT_GRACE_S, AbortSignal, abort_task_and_wait
from .contracts import (
    ExecutionContext,
    RetryScope,
    ToolBusinessError,
    ToolCall,
    ToolError,
    ToolResultMessage,
)
from .registry import ToolDefinition, ToolSnapshot

logger = logging.getLogger(__name__)


def make_aborted_result(call: ToolCall, reason: str) -> ToolResultMessage:
    """构造「本轮已中止」的工具结果（不可重试）。

    AgentLoop 给未执行的 tool_call 补回执时也用它，保证两处口径一致：
    code=ABORTED、retry_scope=never、details 带中止原因。

    Args:
        call: 被中止的工具调用。
        reason: 中止原因（如 ``"user"`` / ``"ctrl+c"``）。

    Returns:
        带 ABORTED 错误码的 ToolResultMessage。
    """
    message = f"本轮已中止，未执行工具: {call.name}"
    return ToolResultMessage(
        tool_call_id=call.id,
        tool_name=call.name,
        content=json.dumps(
            {
                "code": "ABORTED",
                "message": message,
                "retry_scope": "never",
            },
            ensure_ascii=False,
        ),
        is_error=True,
        error=ToolError(code="ABORTED", message=message, retry_scope="never"),
        details={"reason": reason},
    )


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
    """工具执行运行时：先过闸门，再执行。"""

    def __init__(
        self,
        enabled: MutableMapping[str, bool],
        healthy_dependencies: set[str],
        approval_store: ApprovalStore | None = None,
        abort_grace_s: float = ABORT_GRACE_S,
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
    ) -> ToolResultMessage | None:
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
            预检通过返回 None；否则返回错误结果。
        """
        signal = context.signal
        if signal is not None and signal.aborted:
            return self._aborted(call, snapshot.tools.get(call.name), signal)
        outcome = await self._check_access(snapshot, call, context)
        if isinstance(outcome, ToolResultMessage):
            return outcome
        if signal is not None and signal.aborted:
            return self._aborted(call, outcome.tool, signal)
        return None

    async def invoke(
        self,
        snapshot: ToolSnapshot,
        call: ToolCall,
        context: ExecutionContext,
    ) -> ToolResultMessage:
        """执行一次工具调用。

        Args:
            snapshot: 本次执行可见的工具快照。
            call: LLM 发出的工具调用。
            context: 执行上下文。

        Returns:
            闸门拦截时返回带错误的 ToolResultMessage；
            全部通过时进入执行阶段。
        """
        signal = context.signal
        if signal is not None and signal.aborted:
            return self._aborted(call, snapshot.tools.get(call.name), signal)
        prepared = await self._prepare(snapshot, call, context)
        if isinstance(prepared, ToolResultMessage):
            return prepared
        # 中止发生在闸门判定与凭证消费之间：在消费前短路，
        # 避免白白吃掉一次性的审批/确认凭证
        if signal is not None and signal.aborted:
            return self._aborted(call, prepared.tool, signal)
        # 闸门 6/7 的凭证核验：配置了审批存储时，执行前一刻原子消费库内凭证
        rejection = await self._consume_credentials(prepared, call, context)
        if rejection is not None:
            return rejection
        return await self._execute(prepared, call, context)

    async def _consume_credentials(
        self,
        prepared: _Prepared,
        call: ToolCall,
        context: ExecutionContext,
    ) -> ToolResultMessage | None:
        """闸门 6/7（存储模式）：原子消费审批/确认凭证。

        凭证绑定键是 (tool_name, args_digest, channel, user_id, tenant_id,
        trace_id) 而不是 call_id：模型换 call_id 重调同参也只会匹配同一张凭证
        （消费后即失效）；换参数或换用户/租户/会话都会不命中。

        Returns:
            未配置存储或凭证齐全时返回 None；否则返回对应错误结果。
        """
        store = self._approval_store
        if store is None:
            return None
        tool = prepared.tool
        policy = tool.policy
        digest = args_digest(call.arguments)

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
                return self._error(
                    call,
                    tool,
                    "APPROVAL_REQUIRED",
                    f"工具需要人工审批凭证: {tool.name}",
                )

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
                return self._error(
                    call,
                    tool,
                    "CONFIRMATION_REQUIRED",
                    f"工具需要用户确认: {tool.name}",
                )

        return None

    async def _check_access(
        self,
        snapshot: ToolSnapshot,
        call: ToolCall,
        context: ExecutionContext,
    ) -> _ValidatedCall | ToolResultMessage:
        """闸门 1-5 + 业务预检查：判定阶段，不产生业务副作用。"""
        # 闸门 1：工具是否在本次快照里
        if call.name not in snapshot.tools:
            return self._error(
                call,
                None,
                "TOOL_NOT_FOUND",
                f"工具不存在: {call.name}",
            )
        tool = snapshot.tools[call.name]
        policy = tool.policy

        # 闸门 2：策略是否显式拉黑（优先级高于一切）
        if policy.denied:
            return self._error(
                call,
                tool,
                "TOOL_DENIED",
                f"工具被策略拉黑: {tool.name}",
            )

        # 闸门 3：开关是否仍然打开（读实时引用，防 TOCTOU）
        if not self._enabled.get(tool.name, True):
            return self._error(
                call,
                tool,
                "TOOL_DISABLED",
                f"工具已被禁用: {tool.name}",
            )

        # 闸门 4：入参是否满足契约
        try:
            validated = tool.input_model.model_validate(call.arguments)
        except ValidationError as exc:
            return self._error(
                call,
                tool,
                "INVALID_ARGUMENT",
                f"工具入参校验失败: {tool.name}",
                details={"validation_errors": exc.error_count()},
                retry_scope="new_args",
            )

        # 闸门 5：是否具备所需权限（RBAC）
        if policy.permission not in context.permissions:
            return self._error(
                call,
                tool,
                "PERMISSION_DENIED",
                f"缺少权限: {policy.permission}",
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
    ) -> ToolResultMessage | None:
        """执行业务预检查；未声明、通过返回 None，失败一律 fail-closed。"""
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
            return self._error(
                call,
                tool,
                exc.code,
                exc.message,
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
            return self._error(
                call,
                tool,
                "PRECHECK_FAILED",
                f"工具业务预检查异常: {tool.name}",
            )
        if outcome is not None:
            logger.warning(
                "tool_precheck_invalid_result tool=%s call_id=%s",
                tool.name,
                call.id,
            )
            return self._error(
                call,
                tool,
                "PRECHECK_FAILED",
                f"工具业务预检查未返回 None: {tool.name}",
            )
        return None

    async def _prepare(
        self,
        snapshot: ToolSnapshot,
        call: ToolCall,
        context: ExecutionContext,
    ) -> _Prepared | ToolResultMessage:
        """八道闸门 + 业务预检查：判定 + return，无业务副作用。

        Returns:
            全部通过时返回待执行调用；被拦截时返回错误结果。
        """
        outcome = await self._check_access(snapshot, call, context)
        if isinstance(outcome, ToolResultMessage):
            return outcome
        tool = outcome.tool
        policy = tool.policy

        # 闸门 6/7：内存凭证模式（未配置审批存储时）。
        # 配置了审批存储时，凭证在执行前一刻由 _consume_credentials 原子消费。
        if self._approval_store is None:
            # 闸门 6：需要审批的工具必须持有一次性人工审批凭证
            if policy.needs_approval and call.id not in context.approved_call_ids:
                return self._error(
                    call,
                    tool,
                    "APPROVAL_REQUIRED",
                    f"工具需要人工审批凭证: {tool.name}",
                )

            # 闸门 7：需要用户确认的工具必须持有确认记录
            if policy.needs_confirmation and call.id not in context.confirmed_call_ids:
                return self._error(
                    call,
                    tool,
                    "CONFIRMATION_REQUIRED",
                    f"工具需要用户确认: {tool.name}",
                )

        # 闸门 8：前置依赖是否健康
        missing = [
            dep for dep in policy.dependencies if dep not in self._healthy_dependencies
        ]
        if missing:
            return self._error(
                call,
                tool,
                "DEPENDENCY_UNAVAILABLE",
                f"依赖不可用: {', '.join(missing)}",
                details={"missing_dependencies": missing},
                retry_scope="after_recovery",
            )

        return _Prepared(tool=tool, params=outcome.params)

    async def _execute(
        self,
        prepared: _Prepared,
        call: ToolCall,
        context: ExecutionContext,
    ) -> ToolResultMessage:
        """执行阶段：有限重试循环。

        只有「同参可重试」的错误才重试，且要求工具幂等——
        非幂等的写操作（effect=write/commit）超时也绝不自动重放。

        Args:
            prepared: 通过全部闸门后的待执行调用。
            call: 原始工具调用。
            context: 执行上下文。

        Returns:
            成功时 is_error=False 的结果消息；失败时为带错误的结果消息。
        """
        policy = prepared.tool.policy
        signal = context.signal
        result = await self._attempt(prepared, call, context)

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
                return self._aborted(call, prepared.tool, signal)

            # 重试前重查闸门 3：退避窗口里工具可能被禁用，
            # 禁用要"立即生效"，不能因为在重试就绕过。
            if not self._enabled.get(prepared.tool.name, True):
                return self._error(
                    call,
                    prepared.tool,
                    "TOOL_DISABLED",
                    f"工具已被禁用: {prepared.tool.name}",
                )

            delay = policy.retry_backoff_s * (2**retry_no)
            logger.warning(
                "tool_retry tool=%s call_id=%s attempt=%d delay=%.2fs",
                prepared.tool.name,
                call.id,
                retry_no + 1,
                delay,
            )
            if not await self._sleep_or_abort(delay, signal):
                return self._aborted(call, prepared.tool, signal)
            result = await self._attempt(prepared, call, context)

        return result

    async def _attempt(
        self,
        prepared: _Prepared,
        call: ToolCall,
        context: ExecutionContext,
    ) -> ToolResultMessage:
        """单次执行：调用 handler，校验出参，产出结果消息。

        handler 以独立任务运行，与中止信号、超时竞速：
        - 中止信号先到：取消 handler 任务，宽限期内等它收尾，返回 ABORTED；
        - 超时先到：取消 handler 任务，宽限期内等它收尾，返回 TIMEOUT；
        - 外层取消（当前任务被 cancel）：取消 handler 并等待清理后原样上抛。

        Args:
            prepared: 通过全部闸门后的待执行调用。
            call: 原始工具调用。
            context: 执行上下文。

        Returns:
            成功时 is_error=False 的结果消息；失败/超时/中止时为带错误的结果消息。
        """
        tool = prepared.tool
        policy = tool.policy
        signal = context.signal

        # 启动即已中止：handler 根本不运行
        if signal is not None and signal.aborted:
            return self._aborted(call, tool, signal)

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
                return self._error(
                    call,
                    tool,
                    exc.code,
                    exc.message,
                    retry_scope=exc.retry_scope,
                )
            except asyncio.CancelledError:
                # handler 自己在检查点抛出 CancelledError：本轮已中止按 ABORTED 返回，
                # 否则必须往上传播，不能被当成普通失败吞掉
                if signal is not None and signal.aborted:
                    return self._aborted(call, tool, signal)
                logger.warning(
                    "tool_cancelled tool=%s call_id=%s", tool.name, call.id
                )
                raise
            except Exception:
                logger.exception(
                    "tool execution failed: tool=%s call_id=%s",
                    tool.name,
                    call.id,
                )
                return self._error(
                    call,
                    tool,
                    "EXECUTION_FAILED",
                    f"工具执行失败: {tool.name}",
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
            return self._aborted(call, tool, signal)
        else:
            # 超时：取消 handler 并在宽限期内等它收尾
            await abort_task_and_wait(handler_task, self._abort_grace_s)
            return self._error(
                call,
                tool,
                "TIMEOUT",
                f"工具执行超时: {tool.name}",
                retry_scope="same_args",
            )

        try:
            output = tool.output_model.model_validate(raw)
        except ValidationError as exc:
            return self._error(
                call,
                tool,
                "INVALID_OUTPUT",
                f"工具返回结果不符合契约: {tool.name}",
                details={"validation_errors": exc.error_count()},
            )

        logger.info(
            "tool_success tool=%s call_id=%s source=%s version=%s risk=%s",
            tool.name,
            call.id,
            tool.source,
            tool.version,
            policy.risk,
        )
        return ToolResultMessage(
            tool_call_id=call.id,
            tool_name=tool.name,
            content=json.dumps(
                output.model_dump(),
                ensure_ascii=False,
                default=str,
            ),
            is_error=False,
            details={
                "version": tool.version,
                "risk": policy.risk,
                "effect": policy.effect,
                "source": tool.source,
            },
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
    ) -> ToolResultMessage:
        """统一的本轮中止出口：记录日志并返回 ABORTED（不可重试）。"""
        reason = signal.reason or "user"
        logger.warning(
            "tool_aborted_runtime tool=%s call_id=%s reason=%s",
            tool.name if tool is not None else call.name,
            call.id,
            reason,
        )
        return make_aborted_result(call, reason)

    def _error(
        self,
        call: ToolCall,
        tool: ToolDefinition | None,
        code: str,
        message: str,
        details: dict[str, Any] | None = None,
        retry_scope: RetryScope = "never",
    ) -> ToolResultMessage:
        """统一的错误出口：构造错误结果并记录日志。

        retry_scope 会写进 content，模型据此决定下一步：
        换参数重试、等状态恢复，还是直接放弃。
        """
        logger.warning(
            "tool gate rejected: tool=%s call_id=%s code=%s scope=%s",
            tool.name if tool is not None else call.name,
            call.id,
            code,
            retry_scope,
        )
        return ToolResultMessage(
            tool_call_id=call.id,
            tool_name=call.name,
            content=json.dumps(
                {
                    "code": code,
                    "message": message,
                    "retry_scope": retry_scope,
                },
                ensure_ascii=False,
            ),
            is_error=True,
            error=ToolError(code=code, message=message, retry_scope=retry_scope),
            details=details or {},
        )