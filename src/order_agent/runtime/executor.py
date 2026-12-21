"""工具执行运行时：六道闸门。

一次工具调用必须依次通过六道闸门，任何一道不过就短路返回错误结果：

1. TOOL_NOT_FOUND        工具不在本次快照里
2. TOOL_DISABLED         工具已被关掉（读实时开关，防 TOCTOU）
3. INVALID_ARGUMENT      入参不满足契约
4. PERMISSION_DENIED     缺少所需权限
5. APPROVAL_REQUIRED     高风险工具未预先批准
6. DEPENDENCY_UNAVAILABLE 前置依赖不健康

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

from .contracts import (
    ExecutionContext,
    ToolBusinessError,
    ToolCall,
    ToolError,
    ToolResultMessage,
)
from .registry import ToolDefinition, ToolSnapshot

logger = logging.getLogger(__name__)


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
    ) -> None:
        """初始化运行时。

        Args:
            enabled: 工具名 -> 是否启用。**存引用、不拷贝**：
                快照生成之后再把某个工具关掉，这里依然能立刻拦下（TOCTOU 防护）。
            healthy_dependencies: 当前健康的前置依赖名集合。**存引用**，
                可在运行时增删。
        """
        self._enabled = enabled
        self._healthy_dependencies = healthy_dependencies

    def set_tool_enabled(self, name: str, enabled: bool) -> None:
        """运行时开关一个工具。

        闸门 2 读的就是这份实时引用，所以这里一改，下一次调用立刻被拦下。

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
        prepared = self._prepare(snapshot, call, context)
        if isinstance(prepared, ToolResultMessage):
            return prepared
        return await self._execute(prepared, call, context)

    def _prepare(
        self,
        snapshot: ToolSnapshot,
        call: ToolCall,
        context: ExecutionContext,
    ) -> ToolDefinition | ToolResultMessage:
        """六道闸门：全部是判定 + return，无副作用。

        Returns:
            全部通过时返回工具定义；被拦截时返回错误结果。
        """
        # 闸门 1：工具是否在本次快照里
        if call.name not in snapshot.tools:
            return self._error(
                call,
                None,
                "TOOL_NOT_FOUND",
                f"工具不存在: {call.name}",
            )
        tool = snapshot.tools[call.name]

        # 闸门 2：开关是否仍然打开（读实时引用，防 TOCTOU）
        if not self._enabled.get(tool.name, True):
            return self._error(
                call,
                tool,
                "TOOL_DISABLED",
                f"工具已被禁用: {tool.name}",
            )

        # 闸门 3：入参是否满足契约
        try:
            validated = tool.input_model.model_validate(call.arguments)
        except ValidationError as exc:
            return self._error(
                call,
                tool,
                "INVALID_ARGUMENT",
                f"工具入参校验失败: {tool.name}",
                details={"validation_errors": exc.error_count()},
            )

        # 闸门 4：是否具备所需权限
        if tool.permission not in context.permissions:
            return self._error(
                call,
                tool,
                "PERMISSION_DENIED",
                f"缺少权限: {tool.permission}",
            )

        # 闸门 5：高风险工具必须预先批准
        if tool.risk == "high" and call.id not in context.approved_call_ids:
            return self._error(
                call,
                tool,
                "APPROVAL_REQUIRED",
                f"高风险工具需要先获得批准: {tool.name}",
            )

        # 闸门 6：前置依赖是否健康
        missing = [
            dep for dep in tool.dependencies if dep not in self._healthy_dependencies
        ]
        if missing:
            return self._error(
                call,
                tool,
                "DEPENDENCY_UNAVAILABLE",
                f"依赖不可用: {', '.join(missing)}",
                details={"missing_dependencies": missing},
                retryable=True,
            )

        return _Prepared(tool=tool, params=validated.model_dump())

    async def _execute(
        self,
        prepared: _Prepared,
        call: ToolCall,
        context: ExecutionContext,
    ) -> ToolResultMessage:
        """执行阶段：调用 handler，校验出参，产出结果消息。

        Args:
            prepared: 通过全部闸门后的待执行调用。
            call: 原始工具调用。
            context: 执行上下文。

        Returns:
            成功时 is_error=False 的结果消息；失败时为带错误的结果消息。
        """
        tool = prepared.tool
        try:
            raw = await asyncio.wait_for(
                tool.handler(prepared.params, context),
                timeout=tool.timeout_s,
            )
        except ToolBusinessError as exc:
            # 业务失败：保留原始 code / message / retryable
            return self._error(
                call,
                tool,
                exc.code,
                exc.message,
                retryable=exc.retryable,
            )
        except TimeoutError:
            return self._error(
                call,
                tool,
                "TIMEOUT",
                f"工具执行超时: {tool.name}",
                retryable=True,
            )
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
                retryable=False,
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
            tool.risk,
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
                "risk": tool.risk,
                "source": tool.source,
            },
        )

    def _error(
        self,
        call: ToolCall,
        tool: ToolDefinition | None,
        code: str,
        message: str,
        details: dict[str, Any] | None = None,
        retryable: bool = False,
    ) -> ToolResultMessage:
        """统一的错误出口：构造错误结果并记录日志。"""
        logger.warning(
            "tool gate rejected: tool=%s call_id=%s code=%s",
            tool.name if tool is not None else call.name,
            call.id,
            code,
        )
        return ToolResultMessage(
            tool_call_id=call.id,
            tool_name=call.name,
            content=json.dumps(
                {"code": code, "message": message},
                ensure_ascii=False,
            ),
            is_error=True,
            error=ToolError(code=code, message=message, retryable=retryable),
            details=details or {},
        )