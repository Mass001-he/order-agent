"""Trace 契约：span 摘要、TraceSink 协议与受限原文存储。

功能点（为什么需要 trace）：
- trace 是**观测面**：只读、旁路、失败不影响主流程，回答"这一次运行里
  发生了什么、耗时多少、经过了哪些关卡"；
- 与 audit 的分工：audit 是不可篡改的**事实凭证**（同步落证、可干预），
  trace 是可采样的**时序摘要**（允许丢失、不允许拖慢主流程）；
- span 默认只存摘要（digest / 计数 / 状态 / 耗时），**不存工具原文**；
  受限原文只经 :class:`RawPayloadStore`（默认关闭、带 TTL）短暂留存，
  供排障时按 ref 显式取回。

分层约束：本模块只依赖标准库（不 import runtime / audit / llm），
保持纯数据契约，避免反向依赖造成环。
"""

from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

# ------------------------------------------------------------ span 状态与名称

# span 状态：ok=正常结束；error=异常/拒绝/失败结束
SpanStatus = Literal["ok", "error"]

# span 名称常量（功能点：统一观测口径，避免各处拼字符串导致看板对不上）
SPAN_AGENT_RUN = "agent_run"  # 一次 AgentLoop.run() 全程
SPAN_TURN = "turn"  # 一轮「LLM + 工具批次」迭代
SPAN_MODEL_CALL = "model_call"  # 一次模型流式调用
SPAN_TOOL_DISPATCH = "tool_dispatch"  # 一次工具分发（含审批/预算/预检）
SPAN_DECISION = "decision"  # 一次决策审计动作（由 DecisionAuditor 打点）
SPAN_RESULT_GOVERNANCE = "result_governance"  # 一次结果治理关卡
SPAN_CONTEXT_WRITE = "context_write"  # 一次受控结果写回上下文
SPAN_CONTEXT_COMPACTION = "context_compaction"  # 一次上下文预算压缩
SPAN_EXECUTION_ATTEMPT = "execution_attempt"  # 一次工具执行尝试（含重试）
SPAN_TERMINATION = "termination"  # 一次终止判定（自然停/完成/护栏/中止）

# 内存 trace 落点默认容量上限（功能点：超出后丢弃最旧 span，防内存无界增长）
DEFAULT_MAX_TRACE_SPANS = 2048


@dataclass(frozen=True, slots=True)
class TraceSpan:
    """一条 trace 摘要（功能点：只记录结构化摘要，不包含工具原文）。

    Attributes:
        trace_id: 会话/运行追踪 ID（贯穿一次 run() 的全部 span）。
        name: span 名称（SPAN_* 常量之一）。
        status: 结束状态（ok / error）。
        duration_ms: 耗时（毫秒）。
        round_no: 所属轮次编号；不在轮次内时为 None。
        tool_call_id: 关联的工具调用 ID（可空）。
        decision_id: 关联的决策审计 ID（可空）。
        execution_id: 关联的执行审计 ID（可空）。
        raw_digest: 关联的治理前原文摘要（sha256，可空）。
        controlled_digest: 关联的治理后受控摘要（sha256，可空）。
        attributes: 结构化附加摘要（动作、计数、状态码等，禁止放原文）。
    """

    trace_id: str
    name: str
    status: SpanStatus = "ok"
    duration_ms: int = 0
    round_no: int | None = None
    tool_call_id: str = ""
    decision_id: str = ""
    execution_id: str = ""
    raw_digest: str = ""
    controlled_digest: str = ""
    attributes: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class TraceSink(Protocol):
    """Trace 落点协议（功能点：观测面可插拔，默认 Noop 不产生开销）。"""

    def span(
        self,
        name: str,
        *,
        trace_id: str = "",
        status: SpanStatus = "ok",
        duration_ms: int = 0,
        round_no: int | None = None,
        tool_call_id: str = "",
        decision_id: str = "",
        execution_id: str = "",
        raw_digest: str = "",
        controlled_digest: str = "",
        attributes: Mapping[str, Any] | None = None,
    ) -> None:
        """记录一条 span 摘要。"""
        ...


class NoopTraceSink:
    """空 Trace 落点（功能点：默认实现，零开销丢弃全部 span）。"""

    def span(
        self,
        name: str,
        *,
        trace_id: str = "",
        status: SpanStatus = "ok",
        duration_ms: int = 0,
        round_no: int | None = None,
        tool_call_id: str = "",
        decision_id: str = "",
        execution_id: str = "",
        raw_digest: str = "",
        controlled_digest: str = "",
        attributes: Mapping[str, Any] | None = None,
    ) -> None:
        """丢弃 span（功能点：未启用 trace 时的默认行为）。"""
        return None


class InMemoryTraceSink:
    """内存 Trace 落点（功能点：开发调试与测试断言用，可按 trace_id/name 过滤）。

    带容量上限（默认 :data:`DEFAULT_MAX_TRACE_SPANS` 条），满后丢弃最旧 span，
    防止长会话/长运行导致内存无界增长。
    """

    def __init__(self, *, max_spans: int = DEFAULT_MAX_TRACE_SPANS) -> None:
        """初始化内存 span 队列（线程安全）。

        Args:
            max_spans: 最多保留的 span 条数（必须为正数）；满后丢弃最旧。

        Raises:
            ValueError: max_spans 非正数。
        """
        if max_spans <= 0:
            raise ValueError(f"max_spans must be positive, got {max_spans}")
        self._lock = threading.RLock()
        self._max_spans = max_spans
        self._spans: deque[TraceSpan] = deque(maxlen=max_spans)

    @property
    def max_spans(self) -> int:
        """容量上限（最多保留的 span 条数）。"""
        return self._max_spans

    def span(
        self,
        name: str,
        *,
        trace_id: str = "",
        status: SpanStatus = "ok",
        duration_ms: int = 0,
        round_no: int | None = None,
        tool_call_id: str = "",
        decision_id: str = "",
        execution_id: str = "",
        raw_digest: str = "",
        controlled_digest: str = "",
        attributes: Mapping[str, Any] | None = None,
    ) -> None:
        """记录一条 span 摘要（功能点：把调用方传入的摘要固化成 TraceSpan）。

        队列满时自动丢弃最旧的一条（由 bounded deque 保证）。
        """
        span = TraceSpan(
            trace_id=trace_id,
            name=name,
            status=status,
            duration_ms=duration_ms,
            round_no=round_no,
            tool_call_id=tool_call_id,
            decision_id=decision_id,
            execution_id=execution_id,
            raw_digest=raw_digest,
            controlled_digest=controlled_digest,
            attributes=dict(attributes or {}),
        )
        with self._lock:
            self._spans.append(span)

    def spans(
        self,
        *,
        trace_id: str | None = None,
        name: str | None = None,
    ) -> list[TraceSpan]:
        """查询已记录的 span（功能点：测试/调试按 trace_id、name 过滤）。

        Args:
            trace_id: 只取该追踪 ID 的 span；None 不过滤。
            name: 只取该名称的 span；None 不过滤。

        Returns:
            按记录顺序返回的 span 列表（副本）。
        """
        with self._lock:
            return [
                span
                for span in self._spans
                if (trace_id is None or span.trace_id == trace_id)
                and (name is None or span.name == name)
            ]

    def clear(self) -> None:
        """清空已记录的 span（功能点：测试隔离用）。"""
        with self._lock:
            self._spans.clear()


# ------------------------------------------------------------ 受限原文存储


@runtime_checkable
class RawPayloadStore(Protocol):
    """受限原文暂存协议（功能点：默认关闭，仅排障时开启并带 TTL）。"""

    def put(self, payload: str, *, trace_id: str = "", tool_call_id: str = "") -> str:
        """暂存一段原文并返回引用（ref）。"""
        ...

    def get(self, ref: str) -> str | None:
        """按引用取回原文；过期/不存在返回 None。"""
        ...

    def purge_expired(self) -> int:
        """清理已过期条目，返回清理条数。"""
        ...


class InMemoryRawPayloadStore:
    """内存受限原文存储（功能点：可开关、带 TTL 与容量上限的原文暂存）。

    设计要点：
    - 默认不构造（关闭）；只有显式开启 trace 原文留存时才装配；
    - 每条原文带 TTL（默认 300 秒），过期即不可取，避免原文长期驻留；
    - 容量上限（默认 128 条）满后丢弃最旧条目，防止内存膨胀；
    - 只存受控前的原始负载文本（由执行审计在 end 时写入），不存决策内容。
    """

    def __init__(
        self,
        *,
        ttl_s: float = 300.0,
        max_entries: int = 128,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """初始化原文存储。

        Args:
            ttl_s: 条目存活秒数（必须为正数）。
            max_entries: 最多保留条目数（必须为正数）。
            clock: 单调时钟（测试可注入假时钟）。

        Raises:
            ValueError: ttl_s 或 max_entries 非正数。
        """
        if ttl_s <= 0:
            raise ValueError(f"ttl_s must be positive, got {ttl_s}")
        if max_entries <= 0:
            raise ValueError(f"max_entries must be positive, got {max_entries}")
        self._ttl_s = ttl_s
        self._max_entries = max_entries
        self._clock = clock
        self._lock = threading.RLock()
        # ref -> (原文, 过期时刻, 插入顺序)
        self._entries: dict[str, tuple[str, float, int]] = {}
        self._seq = 0

    def _purge_locked(self) -> int:
        """内部：清理过期条目（调用方需持锁），返回清理条数。"""
        now = self._clock()
        expired = [
            ref for ref, (_payload, expires_at, _seq) in self._entries.items()
            if expires_at <= now
        ]
        for ref in expired:
            del self._entries[ref]
        return len(expired)

    def put(self, payload: str, *, trace_id: str = "", tool_call_id: str = "") -> str:
        """暂存一段原文并返回 ref（功能点：排障时取回受控前原文）。

        Args:
            payload: 原始负载文本。
            trace_id: 追踪 ID（仅作上下文语义，不参与寻址）。
            tool_call_id: 工具调用 ID（仅作上下文语义，不参与寻址）。

        Returns:
            ``raw://<hex>`` 形式的引用。
        """
        # trace_id / tool_call_id 暂不落键：ref 本身足够寻址，且避免无谓索引
        del trace_id, tool_call_id
        with self._lock:
            self._purge_locked()
            # 容量满：丢弃最早插入的条目（插入顺序单调递增）
            if len(self._entries) >= self._max_entries:
                oldest_ref = min(
                    self._entries, key=lambda ref: self._entries[ref][2]
                )
                del self._entries[oldest_ref]
            self._seq += 1
            ref = f"raw://{uuid.uuid4().hex}"
            self._entries[ref] = (
                payload,
                self._clock() + self._ttl_s,
                self._seq,
            )
            return ref

    def get(self, ref: str) -> str | None:
        """按 ref 取回原文；过期或不存在返回 None（功能点：显式取回入口）。"""
        with self._lock:
            self._purge_locked()
            entry = self._entries.get(ref)
            if entry is None:
                return None
            payload, _expires_at, _seq = entry
            return payload

    def purge_expired(self) -> int:
        """清理过期条目，返回清理条数（功能点：显式回收入口）。"""
        with self._lock:
            return self._purge_locked()


__all__ = [
    "SPAN_AGENT_RUN",
    "SPAN_CONTEXT_COMPACTION",
    "SPAN_CONTEXT_WRITE",
    "SPAN_DECISION",
    "SPAN_EXECUTION_ATTEMPT",
    "SPAN_MODEL_CALL",
    "SPAN_RESULT_GOVERNANCE",
    "SPAN_TERMINATION",
    "SPAN_TOOL_DISPATCH",
    "SPAN_TURN",
    "DEFAULT_MAX_TRACE_SPANS",
    "InMemoryRawPayloadStore",
    "InMemoryTraceSink",
    "NoopTraceSink",
    "RawPayloadStore",
    "SpanStatus",
    "TraceSink",
    "TraceSpan",
]
