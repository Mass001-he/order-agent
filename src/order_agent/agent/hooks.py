"""AgentLoop 阶段钩子：业务只接 hook，不改内核（对齐 pi agent 的 config hooks）。

开放的阶段钩子面（AgentHooks）：
- context_transforms：每轮调模型前的上下文变换链（对齐 pi 的 transformContext）。
  入参是持久历史的隔离副本（逐条浅拷贝）与本轮 RoundContext；返回本轮请求
  视图（新消息列表），**不写对话历史**；支持同步 / 异步可调用对象。单个 hook
  抛异常或返回非法类型时降级跳过（告警并保留上一步视图），不打断主循环。
- finish_turn：停止护栏钩子（默认调度将继续下一轮前裁决，见 contracts.TurnReport）。
- finalize：结果映射钩子（内核停止事实 LoopResult -> 对外 RunOutcome）。

不开放为 hook 的内核不变量（业务 hook 不得改写）：
- 消息历史写入与 tool_call / 回执配对（agent.tool_dispatch.write_tool_results）；
- 事件闭合（agent.emitter.EventEmitter）；
- 结果治理唯一关卡（runtime.governor.ResultGovernor）；
- 完成契约与严格模式兜底（agent.contracts.StopKind / agent.guard.finalize_outcome）。

约束：本模块不依赖 agent.loop，避免循环依赖。
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..llm.contracts import Message
from .contracts import GuardVerdict, LoopResult, RoundContext, RunOutcome, TurnReport

logger = logging.getLogger(__name__)

# 上下文变换钩子：每轮调模型前把请求视图变换为新列表（对齐 pi 的 transformContext）
ContextTransform = Callable[
    [Sequence[Message], RoundContext],
    Sequence[Message] | Awaitable[Sequence[Message]],
]

# 停止护栏钩子：返回 None / action="continue" 放行进入下一轮，action="end" 叫停
FinishTurnHook = Callable[[TurnReport], GuardVerdict | None]

# 结果映射钩子：把内核停止事实 LoopResult 映射为对外 RunOutcome
FinalizeHook = Callable[[LoopResult], RunOutcome]

# 附加上下文拼进 system 消息时的默认分隔头
DEFAULT_SYSTEM_CONTEXT_HEADER = "\n\n[附加上下文]\n"


@dataclass(frozen=True, slots=True)
class AgentHooks:
    """AgentLoop 阶段钩子集合（业务扩展面：只挂 hook，不改 loop）。

    Attributes:
        context_transforms: 每轮调模型前的上下文变换链（按序串行，前一个输出是
            后一个输入）。返回本轮请求视图，不写对话历史；支持同步 / 异步
            callable。单个 transform 异常或返回非法类型时降级跳过（告警 +
            保留上一步结果），不打断主循环。
        finish_turn: 停止护栏钩子（如 LoopGuard.after_turn）。仅在"默认调度将
            继续下一轮"的轮次调用；返回 action="end" 的 GuardVerdict 叫停本次
            run；抛异常按 fail-closed 收束（failed / GUARD_ERROR）。
        finalize: 结果映射钩子（如 LoopGuard.finalize）。未装配时用严格模式映射
            finalize_outcome；抛异常按 fail-closed 返回 failed / GUARD_ERROR，
            并保留 result.text。
    """

    context_transforms: tuple[ContextTransform, ...] = ()
    finish_turn: FinishTurnHook | None = None
    finalize: FinalizeHook | None = None


def append_system_context(
    messages: Sequence[Message],
    text: str | None,
    *,
    header: str = DEFAULT_SYSTEM_CONTEXT_HEADER,
) -> list[Message]:
    """把一段非持久化上下文拼到请求视图第一条 system 消息末尾（不修改原消息）。

    功能点：上下文注入通用助手（planning 进度卡、RAG 片段等共用），对齐
    pi 的 transformContext 风格——只生成新列表，不改持久历史。

    Args:
        messages: 当前请求视图消息（只读）。
        text: 要追加的上下文文本；None / 空串时原样返回新列表（不套分隔头）。
        header: 拼接在上下文文本前的固定分隔头。

    Returns:
        注入后的新消息列表；历史里没有 system 消息时在最前插入一条仅含
        该上下文的新 system 消息（不再套分隔头）。
    """
    if not text:
        return [dict(message) for message in messages]
    block = header + text
    injected: list[Message] = []
    replaced = False
    for message in messages:
        if not replaced and message.get("role") == "system":
            content = message.get("content")
            base = content if isinstance(content, str) else ""
            injected.append({**message, "content": base + block})
            replaced = True
        else:
            injected.append(dict(message))
    if not replaced:
        injected.insert(0, {"role": "system", "content": text})
    return injected


def _is_message_list(value: Any) -> bool:
    """校验上下文变换返回值是否是消息序列（防止 hook 返回错类型破坏请求）。"""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        return False
    return all(isinstance(message, Mapping) for message in value)


async def apply_context_transforms(
    transforms: Sequence[ContextTransform],
    messages: Sequence[Message],
    round_ctx: RoundContext,
) -> list[Message]:
    """串行应用上下文变换链，返回本轮请求视图（功能点：通用上下文 hook）。

    隔离语义：持久历史不会被 hook 改写——起始视图就是逐条浅拷贝的新列表，
    每个 transform 的输出再拷贝后传给下一个。
    失败语义：单个 transform 抛异常或返回非法类型时降级跳过（告警并保留
    上一步视图），不打断主循环（上下文注入是辅助能力，不做 fail-closed）。
    取消语义：CancelledError 等 BaseException 原样上抛（不吞任务取消）。

    Args:
        transforms: 按序执行的上下文变换钩子元组。
        messages: 持久对话历史（只读）。
        round_ctx: 本轮组装好的上下文（快照 / 工具声明 / 执行上下文与中止信号）。

    Returns:
        本轮发给模型的请求视图消息列表（新列表，不复用入参对象）。
    """
    current: list[Message] = [dict(message) for message in messages]
    for index, transform in enumerate(transforms):
        try:
            result = transform(current, round_ctx)
            if inspect.isawaitable(result):
                result = await result
            if not _is_message_list(result):
                raise TypeError(
                    "context transform 必须返回消息序列，"
                    f"实际为 {type(result).__name__}"
                )
            current = [dict(message) for message in result]
        except Exception as exc:  # noqa: BLE001 - 上下文钩子失败降级，不打断主循环
            logger.warning(
                "context_transform_failed index=%d hook=%s err=%s",
                index,
                getattr(transform, "__qualname__", type(transform).__name__),
                exc,
            )
    return current
