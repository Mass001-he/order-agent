"""上下文预算变换：模型调用前把最旧的 tool 消息压缩为占位 JSON。

功能点（v2 结果治理链路 · 上下文预算 / 通用 context transform hook）：
- 作为 AgentLoop 的上下文变换钩子（hooks.context_transforms 的内置实现），
  每次模型调用前统计本轮请求视图中 role="tool" 消息的 content 总字符数；
- 超出 ``max_chars`` 时，按"最旧优先"的确定性顺序把 tool 消息压缩为
  占位 JSON（``{"status": "compacted", "data": null, "meta": {...}}``），
  直到总长度回到预算之内；
- 压缩**只改写 content、不删除消息**：assistant 的 tool_calls 与 tool 回执
  的配对关系保持不变（上游要求每个 tool_call 都有对应回执）；
- 视图级压缩：只改本轮请求视图（hook 入参已是隔离副本），不写持久历史；
- 不调用模型（确定性压缩），每条首次发生的压缩写一条 context_compaction
  决策审计并打一条 context_compaction trace span（同一 (tool_call_id, 压缩前
  摘要) 只落一次，避免每轮重复留证）；
- 占位 JSON 比原 content 更长时跳过该条（避免越压越大）。

约束：本模块不依赖 agent.loop，避免循环依赖；审计/trace 失败只告警，
不阻断主循环（压缩本身是低风险优化动作）。
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ..audit.decision import DecisionAuditor
from ..llm.contracts import Message
from ..trace.contracts import SPAN_CONTEXT_COMPACTION, TraceSink
from .contracts import RoundContext
from .hooks import ContextTransform

logger = logging.getLogger(__name__)

# 压缩占位信封的固定原因码（功能点：模型据此知道该结果被预算压缩过）
COMPACTION_REASON = "CONTEXT_BUDGET"


def _sha256(text: str) -> str:
    """计算文本的 SHA-256 十六进制摘要（功能点：压缩前后摘要留证）。"""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _tool_name_index(messages: list[Message]) -> dict[str, str]:
    """构建 tool_call_id -> 工具名 的索引（功能点：占位 JSON 标注原工具名）。

    遍历 assistant 消息的 tool_calls（OpenAI 形状），兼容两种工具名位置：
    ``entry["function"]["name"]`` 与 ``entry["name"]``。

    Args:
        messages: 对话历史。

    Returns:
        {tool_call_id: tool_name} 映射（只收非空 id）。
    """
    index: dict[str, str] = {}
    for message in messages:
        if message.get("role") != "assistant":
            continue
        tool_calls = message.get("tool_calls")
        if not isinstance(tool_calls, list):
            continue
        for entry in tool_calls:
            if not isinstance(entry, dict):
                continue
            call_id = entry.get("id")
            if not isinstance(call_id, str) or not call_id:
                continue
            name = ""
            function = entry.get("function")
            if isinstance(function, dict):
                raw_name = function.get("name")
                if isinstance(raw_name, str):
                    name = raw_name
            if not name:
                raw_name = entry.get("name")
                if isinstance(raw_name, str):
                    name = raw_name
            index[call_id] = name
    return index


def _placeholder(tool_name: str, original_chars: int) -> str:
    """构造压缩占位 JSON（功能点：保持受控信封形状的确定性占位）。

    Args:
        tool_name: 原工具名（可为空串）。
        original_chars: 被压缩前原 content 的字符数。

    Returns:
        占位 JSON 字符串。
    """
    payload: dict[str, Any] = {
        "status": "compacted",
        "data": None,
        "meta": {
            "compacted": True,
            "reason": COMPACTION_REASON,
            "tool": tool_name,
            "original_chars": original_chars,
        },
    }
    return json.dumps(payload, ensure_ascii=False)


@dataclass(frozen=True, slots=True)
class CompactedTool:
    """一条被上下文预算压缩的 tool 消息事实（功能点：压缩留证）。

    Attributes:
        tool_call_id: 被压缩回执的 tool_call_id。
        tool_name: 对应工具名（索引不到时为空串）。
        before: 压缩前 content。
        after: 压缩后占位 JSON。
    """

    tool_call_id: str
    tool_name: str
    before: str
    after: str


def compact_tool_messages(
    messages: list[Message],
    *,
    max_chars: int | None,
) -> list[CompactedTool]:
    """按字符预算压缩最旧的 tool 消息 content（功能点：上下文预算控制核心）。

    只改 content 不删消息，tool_calls 与回执始终成对；原地改写传入列表，
    调用方负责传入隔离副本（hook 链已隔离持久历史）。

    Args:
        messages: 消息列表（原地修改 tool 消息 content）。
        max_chars: tool 消息 content 的总字符预算；None 或 <=0 表示不压缩。

    Returns:
        被压缩消息的明细列表（按压缩顺序）；空列表表示未发生压缩。
    """
    if max_chars is None or max_chars <= 0:
        return []

    total = 0
    for message in messages:
        if message.get("role") == "tool":
            content = message.get("content")
            if isinstance(content, str):
                total += len(content)
    if total <= max_chars:
        return []

    name_index = _tool_name_index(messages)
    compacted: list[CompactedTool] = []

    for message in messages:
        if total <= max_chars:
            break
        if message.get("role") != "tool":
            continue
        old_content = message.get("content")
        if not isinstance(old_content, str) or not old_content:
            continue
        raw_call_id = message.get("tool_call_id")
        tool_call_id = raw_call_id if isinstance(raw_call_id, str) else ""
        tool_name = name_index.get(tool_call_id, "")
        new_content = _placeholder(tool_name, len(old_content))
        # 占位比原文还长时不压缩（避免越压越大）
        if len(new_content) >= len(old_content):
            continue
        message["content"] = new_content
        total -= len(old_content) - len(new_content)
        compacted.append(
            CompactedTool(
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                before=old_content,
                after=new_content,
            )
        )
    return compacted


def make_context_budget_transform(
    *,
    max_chars: int | None,
    trace_id: str = "",
    decision_auditor: DecisionAuditor | None = None,
    trace: TraceSink | None = None,
    user_id: str = "",
    tenant_id: str = "",
) -> ContextTransform:
    """构造上下文预算变换钩子（功能点：上下文预算控制 / context transform）。

    每轮调模型前把本轮请求视图中最旧的 tool 消息压缩为占位 JSON；
    同一 (tool_call_id, 压缩前内容摘要) 的审计与 span 只落一次，避免每轮
    重复留证；max_chars 为 None 或 <=0 时是恒等变换（只返回隔离副本）。

    Args:
        max_chars: tool 消息 content 的总字符预算；None 或 <=0 表示不压缩。
        trace_id: 追踪 ID（写入决策审计与 span）。
        decision_auditor: 决策审计器；None 时只压缩不落决策审计。
        trace: trace 落点；None 时不打 span。
        user_id: 会话用户标识。
        tenant_id: 会话租户标识。

    Returns:
        上下文变换钩子（同步 callable：messages, round_ctx -> 新消息列表）。
    """
    audited: set[tuple[str, str]] = set()

    def transform(
        messages: Sequence[Message], round_ctx: RoundContext
    ) -> list[Message]:
        # 功能点：视图隔离——只压缩本轮请求副本，不改写持久历史
        view: list[Message] = [dict(message) for message in messages]
        compacted = compact_tool_messages(view, max_chars=max_chars)
        fresh: list[CompactedTool] = []
        for record in compacted:
            key = (record.tool_call_id, _sha256(record.before))
            if key in audited:
                continue
            audited.add(key)
            fresh.append(record)
        if not fresh:
            return view
        round_no = round_ctx.context.round_no
        # 功能点：首次发生的压缩落决策审计 + trace span（按轮次标注）
        for record in fresh:
            _audit_compaction(
                decision_auditor=decision_auditor,
                trace_id=trace_id,
                round_no=round_no,
                user_id=user_id,
                tenant_id=tenant_id,
                tool_call_id=record.tool_call_id,
                tool_name=record.tool_name,
                before=record.before,
                after=record.after,
            )
        _emit_span(
            trace=trace,
            trace_id=trace_id,
            round_no=round_no,
            compacted_count=len(fresh),
            freed_chars=sum(len(r.before) - len(r.after) for r in fresh),
            max_chars=max_chars if max_chars is not None else 0,
        )
        return view

    return transform


def _audit_compaction(
    *,
    decision_auditor: DecisionAuditor | None,
    trace_id: str,
    round_no: int | None,
    user_id: str,
    tenant_id: str,
    tool_call_id: str,
    tool_name: str,
    before: str,
    after: str,
) -> None:
    """为单条压缩落一条决策审计（功能点：context_compaction / compress）。

    审计写失败只记告警：压缩是低风险优化动作，且 DecisionAuditor 已按
    风险分级处理（低风险默认降级）。
    """
    if decision_auditor is None:
        return
    try:
        decision_auditor.emit(
            decision_point="context_compaction",
            actor="loop",
            verdict="compress",
            trace_id=trace_id,
            round_no=round_no,
            user_id=user_id,
            tenant_id=tenant_id,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            reason_code=COMPACTION_REASON,
            before_digest=_sha256(before),
            after_digest=_sha256(after),
            detail={
                "original_chars": len(before),
                "compacted_chars": len(after),
            },
        )
    except Exception as exc:  # noqa: BLE001 - 压缩审计失败不阻断主循环
        logger.warning(
            "context_compaction_audit_failed call_id=%s err=%s",
            tool_call_id or "-",
            exc,
        )


def _emit_span(
    *,
    trace: TraceSink | None,
    trace_id: str,
    round_no: int | None,
    compacted_count: int,
    freed_chars: int,
    max_chars: int,
) -> None:
    """打一条 context_compaction trace span（功能点：压缩观测摘要）。

    span 失败只告警，绝不影响主循环。
    """
    if trace is None:
        return
    try:
        trace.span(
            SPAN_CONTEXT_COMPACTION,
            trace_id=trace_id,
            round_no=round_no,
            attributes={
                "compacted_count": compacted_count,
                "freed_chars": freed_chars,
                "max_chars": max_chars,
            },
        )
    except Exception:  # noqa: BLE001 - trace 是观测面，不允许打断主循环
        logger.warning("trace_span_failed name=context_compaction")


__all__ = [
    "COMPACTION_REASON",
    "CompactedTool",
    "compact_tool_messages",
    "make_context_budget_transform",
]
